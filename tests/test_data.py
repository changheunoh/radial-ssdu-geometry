import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trajectory_ssdu.data import (  # noqa: E402
    BreastFile,
    DEFAULT_EXCLUDED_SUBJECTS,
    EXPECTED_FILE_BYTES,
    _kz_fft_slice,
    eligible_files,
    is_supported_kspace_shape,
    load_slices_all_spokes,
    parse_breast_file,
)


class DatasetPolicyTests(unittest.TestCase):
    def test_filename_parser_and_subject_exclusions(self):
        parsed = parse_breast_file(Path("fastMRI_breast_070_1.h5"))
        self.assertIsNotNone(parsed)
        self.assertEqual((parsed.subject, parsed.segment), (70, 1))
        self.assertEqual(DEFAULT_EXCLUDED_SUBJECTS, frozenset({70, 237, 272}))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fastMRI_breast_070_2.h5"
            path.touch()
            item = BreastFile(path=path, subject=70, segment=2)
            self.assertEqual(
                eligible_files([item], expected_bytes=path.stat().st_size), []
            )

    def test_incomplete_files_and_unknown_shapes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fastMRI_breast_001_1.h5"
            path.touch()
            item = BreastFile(path=path, subject=1, segment=1)
            self.assertNotEqual(path.stat().st_size, EXPECTED_FILE_BYTES)
            self.assertEqual(eligible_files([item]), [])
        for partitions in (83, 90, 98):
            self.assertTrue(
                is_supported_kspace_shape((2, 288, 640, 16, partitions))
            )
        self.assertFalse(is_supported_kspace_shape((2, 288, 640, 16, 84)))

    def test_streaming_kz_slice_matches_full_centered_fft(self):
        rng = np.random.default_rng(3)
        acquired = (
            rng.standard_normal((3, 2, 4, 5), dtype=np.float32)
            + 1j * rng.standard_normal((3, 2, 4, 5), dtype=np.float32)
        )
        images_per_slab = 8
        center_partition = 2
        shift = images_per_slab // 2 - center_partition
        zero_filled = np.zeros(
            (images_per_slab,) + acquired.shape[1:], dtype=np.complex64
        )
        zero_filled[shift : shift + acquired.shape[0]] = acquired
        expected = np.fft.fftshift(
            np.fft.fft(
                np.fft.ifftshift(zero_filled, axes=0), axis=0, norm="ortho"
            ),
            axes=0,
        )
        for slice_index in range(images_per_slab):
            np.testing.assert_allclose(
                _kz_fft_slice(
                    acquired,
                    slice_index=slice_index,
                    images_per_slab=images_per_slab,
                    center_partition=center_partition,
                ),
                expected[slice_index],
                rtol=1e-6,
                atol=1e-6,
            )

    def test_multi_slice_stream_matches_repeated_slice_transform(self):
        import h5py

        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fastMRI_breast_001_1.h5"
            raw = rng.standard_normal((2, 6, 8, 3, 5)).astype(np.float32)
            with h5py.File(path, "w") as handle:
                dataset = handle.create_dataset("kspace", data=raw)
                dataset.attrs["centerPartition"] = 2
                dataset.attrs["imagesPerSlab"] = 8
            with patch(
                "trajectory_ssdu.data.is_supported_kspace_shape",
                return_value=True,
            ):
                actual = load_slices_all_spokes(
                    path,
                    (1, 6),
                    readout_crop=8,
                    images_per_slab=8,
                    center_partition=2,
                    spoke_chunk=2,
                )
            acquired = np.transpose(raw[0] + 1j * raw[1], (3, 2, 0, 1))
            expected = np.stack(
                [_kz_fft_slice(acquired, index, 8, 2) for index in (1, 6)]
            )
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
