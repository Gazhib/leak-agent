import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest import TestCase

from leak_agent.analysis.rules import analyze_files
from leak_agent.repository.discovery import discover_candidate_files


class AnalyzeFilesTests(TestCase):
    def test_reports_assigned_and_inline_transforms_with_source_lines(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.py"
            path.write_text(
                "scaled = scaler.fit_transform(X)\n"
                "train, test = train_test_split(scaled)\n"
                "train, test = selection.train_test_split(scaler.fit_transform(X))\n",
                encoding="utf-8",
            )
            assigned, inline = analyze_files([path])

        self.assertEqual(assigned.rule, "fit_transform_before_split")
        self.assertEqual((assigned.transform.line, assigned.split.line), (1, 2))
        self.assertEqual(assigned.transform.code, "scaled = scaler.fit_transform(X)")
        self.assertEqual(inline.transform.line, 3)

    def test_ignores_reassigned_values_and_preprocessing_after_split(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.py"
            path.write_text(
                "scaled = scaler.fit_transform(other)\n"
                "scaled, y = X, labels\n"
                "train, test = train_test_split(scaled)\n"
                "train = scaler.fit_transform(train)\n",
                encoding="utf-8",
            )
            self.assertEqual(analyze_files([path]), [])

    def test_tracks_notebook_cells_and_continues_after_invalid_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "study.ipynb"
            path.write_text(json.dumps({"cells": [
                {"cell_type": "code", "source": "%matplotlib inline"},
                {"cell_type": "code", "source": ["scaled = scaler.fit_transform(X)\n"]},
                {"cell_type": "markdown", "source": "Describe experiment"},
                {"cell_type": "code", "source": "train_test_split(scaled)"},
            ]}), encoding="utf-8")
            (finding,) = analyze_files([path])

        self.assertEqual((finding.transform.cell, finding.split.cell), (2, 4))


class PreprocessingAnalysisTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def write(self, name, code):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dedent(code).lstrip(), encoding="utf-8")
        return path

    def test_flags_dataset_statistics_in_normalization_and_column_imputation(self):
        path = self.write("experiment.py", """
            import numpy as np
            stats = np
            df["age"] = df["age"].fillna(df["age"].median())
            data = (df - stats.mean(df, axis=0)) / df.std()
            train_test_split(data)
        """)

        findings = analyze_files([path])
        self.assertEqual(
            {finding.rule: finding.transform.line for finding in findings},
            {"imputation_before_split": 3, "normalization_before_split": 4},
        )
        self.assertTrue(all(finding.split.line == 5 for finding in findings))

    def test_tracks_estimator_fitting_and_aliased_cross_validation(self):
        path = self.write("experiment.py", """
            from sklearn.model_selection import KFold as Folds
            from sklearn.preprocessing import StandardScaler as Scaler
            scaler = Scaler()
            scaler.fit(X)
            cv = Folds()
            for train_idx, test_idx in cv.split(X):
                train(X, train_idx)
        """)

        (finding,) = analyze_files([path])
        self.assertEqual(finding.rule, "normalization_before_split")
        self.assertEqual(finding.transform.code, "scaler.fit(X)")
        self.assertEqual(finding.split.code, "cv.split(X)")

    def test_tracks_augmentations_and_resampling_before_a_split(self):
        path = self.write("augment.py", """
            from sklearn.model_selection import train_test_split as split
            from torchvision.transforms import RandomHorizontalFlip as Flip
            flip = Flip()
            augmented = flip(images)
            combined = np.concatenate([images, augmented])
            split(combined)
            features, labels = SMOTE().fit_resample(X, y)
            split(features, labels)
        """)

        flip, resample = analyze_files([path])
        self.assertEqual([flip.rule, resample.rule], ["augmentation_before_split"] * 2)
        self.assertEqual((flip.transform.line, flip.split.line), (4, 6))
        self.assertEqual((resample.transform.line, resample.split.line), (7, 8))

    def test_leaves_training_only_and_row_wise_preprocessing_unflagged(self):
        path = self.write("train.py", """
            x_train, x_test = train_test_split(X)
            scaler = StandardScaler()
            scaler.fit(x_train)
            scaler.transform(x_test)
            rows = (other - other.mean(axis=1)) / other.std(axis=1)
            train_test_split(rows)
            train_test_split(other.fillna(0))
            train_test_split(unrelated)
        """)

        self.assertEqual(analyze_files([path]), [])

    def test_tracks_global_scaling_into_cross_validation_helpers(self):
        path = self.write("experiment.py", """
            from sklearn.model_selection import cross_val_score as score
            from sklearn.preprocessing import scale
            scaled = scale(X)
            score(model, X=scaled, y=labels)
            score(model, scale(other, axis=1), labels)
        """)

        (finding,) = analyze_files([path])
        self.assertEqual(finding.rule, "normalization_before_split")
        self.assertEqual((finding.transform.line, finding.split.line), (3, 4))

    def test_keeps_mutually_exclusive_branches_separate(self):
        path = self.write("train.py", """
            features = X
            if inspect_only:
                features = StandardScaler().fit_transform(features)
            else:
                train_test_split(features)
        """)

        self.assertEqual(analyze_files([path]), [])

    def test_traces_aliases_and_helper_returns_through_a_branch(self):
        path = self.write("train.py", """
            def transform(batch):
                return SimpleImputer().fit_transform(batch)

            def prepare(data, enabled):
                result = transform(data) if enabled else data
                return result

            alias = prepare(X, enable_imputation)
            features = alias
            train_test_split(features)
        """)

        (finding,) = analyze_files([path])
        self.assertEqual(finding.rule, "imputation_before_split")
        self.assertEqual(finding.transform.line, 2)
        self.assertEqual(finding.split.line, 10)
        self.assertEqual(
            [edge.code for edge in finding.call_path],
            ["prepare(X, enable_imputation)", "transform(data)"],
        )

    def test_follows_a_repository_helper_outside_the_candidate_list(self):
        helper = self.write("features.py", """
            def standardize(X):
                return (X - X.mean()) / X.std()
        """)
        entry = self.write("experiments/study.py", """
            from features import standardize as prepare
            from sklearn.model_selection import train_test_split as holdout

            holdout(prepare(X))
        """)
        candidates = discover_candidate_files(self.root)

        self.assertEqual(candidates, [entry])
        (finding,) = analyze_files(candidates, repository_root=self.root)
        self.assertEqual(finding.transform.path, helper)
        self.assertEqual(finding.split.path, entry)
        self.assertEqual([(edge.path, edge.code) for edge in finding.call_path], [(entry, "prepare(X)")])
