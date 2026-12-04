import pytest

from chromalux.data import LOLv2RealDataset, load_split, pair_images


def test_pairs_by_sorted_position(tiny_dataset):
    low, high = load_split(tiny_dataset, "Train")
    assert len(low) == 4
    assert [p.name[3:] for p in low] == [p.name[6:] for p in high]


def test_mismatched_counts_raise(tiny_dataset):
    (tiny_dataset / "Train" / "Normal" / "normal00000.png").unlink()
    with pytest.raises(ValueError):
        pair_images(tiny_dataset / "Train" / "Low", tiny_dataset / "Train" / "Normal")


@pytest.mark.parametrize("train", [True, False])
def test_crops_and_pads_to_crop_size(tiny_dataset, train):
    # 128 > image height (80), so this also exercises reflect padding.
    ds = LOLv2RealDataset(*load_split(tiny_dataset, "Train"), crop_size=128, train=train)
    low, high, name = ds[0]
    assert low.shape == high.shape == (3, 128, 128)
    assert name.startswith("low")
