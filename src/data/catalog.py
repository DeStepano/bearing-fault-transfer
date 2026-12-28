"""Fixed catalogue and split definitions for the Paderborn Bearing Dataset.

Source: Zenodo record 15845309 (Paderborn Bearing Dataset, Jurgen van den
Hoogen, DOI 10.5281/zenodo.15845309), and Lessmeier et al., PHME 2016.
Archive sizes and checksums follow the Zenodo API metadata.
"""
from __future__ import annotations

ZENODO_RECORD = 15845309
ZENODO_DOI = "10.5281/zenodo.15845309"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD}"

LABELS = ("normal", "inner", "outer")
LABEL_TO_INDEX = {name: i for i, name in enumerate(LABELS)}

CHANNELS = ("vibration_1", "phase_current_1", "phase_current_2")
CONTRACT_CHANNELS = ("vibration", "current_1", "current_2")

BASELINE_CONDITION = "N15_M07_F10"
SPEED_SHIFT_CONDITION = "N09_M07_F10"
TORQUE_SHIFT_CONDITION = "N15_M01_F10"
FORCE_SHIFT_CONDITION = "N15_M07_F04"
CONDITIONS = (
    BASELINE_CONDITION,
    SPEED_SHIFT_CONDITION,
    TORQUE_SHIFT_CONDITION,
    FORCE_SHIFT_CONDITION,
)
CONDITION_SETTINGS = {
    "N15_M07_F10": {"speed_rpm": 1500, "torque_nm": 0.7, "radial_force_n": 1000},
    "N09_M07_F10": {"speed_rpm": 900, "torque_nm": 0.7, "radial_force_n": 1000},
    "N15_M01_F10": {"speed_rpm": 1500, "torque_nm": 0.1, "radial_force_n": 1000},
    "N15_M07_F04": {"speed_rpm": 1500, "torque_nm": 0.7, "radial_force_n": 400},
}

FS_NOMINAL = 64000
FS_TARGET = 12000
DURATION_S = 4.0
REPEATS = 20

# Bearing ID -> three-class label. KB bearings (mixed damage) are excluded.
BEARINGS: dict[str, str] = {}
for _bid in ("K001", "K002", "K003", "K004", "K005", "K006"):
    BEARINGS[_bid] = "normal"
for _bid in (
    "KI01",
    "KI03",
    "KI04",
    "KI05",
    "KI07",
    "KI08",
    "KI14",
    "KI16",
    "KI17",
    "KI18",
    "KI21",
):
    BEARINGS[_bid] = "inner"
for _bid in (
    "KA01",
    "KA03",
    "KA04",
    "KA05",
    "KA06",
    "KA07",
    "KA09",
    "KA15",
    "KA16",
    "KA22",
    "KA30",
):
    BEARINGS[_bid] = "outer"

EXCLUDED_BEARINGS = {
    "KB23": "mixed inner and outer ring damage (not a single-class target)",
    "KB24": "mixed inner and outer ring damage (not a single-class target)",
    "KB27": "mixed inner and outer ring damage (not a single-class target)",
}

# Archive name -> (bytes, md5) from the Zenodo record metadata.
ARCHIVES: dict[str, tuple[int, str]] = {
    "K001.rar": (173881721, "af6dc58283d356cd438e7738a2d525b8"),
    "K002.rar": (161981588, "88631bc0081a6470846d18189d46381d"),
    "K003.rar": (173194389, "08b61792e1058dc47dd21071666bca2c"),
    "K004.rar": (163337851, "5b9fde1c6d754806539f9a890ee6bbdd"),
    "K005.rar": (167366765, "28d91412ad14583fbdfda958b64a8267"),
    "K006.rar": (175997605, "b36389294fc5a21539d9fcfacfa3604a"),
    "KA01.rar": (166571438, "5627ec9320199078205db5325c1c2f84"),
    "KA03.rar": (176196084, "0bba6927ac1732d23934a909af4c1fc6"),
    "KA04.rar": (180920703, "f87503ed69a624ba6e1d9e573e6c09fb"),
    "KA05.rar": (163644977, "22b6ffd9ff083f084918c34f6ddcc538"),
    "KA06.rar": (164139086, "be58a820fee4851b2c16a97a88c282cb"),
    "KA07.rar": (160346192, "185e3de688149ebabf20c51d80fd7dd8"),
    "KA09.rar": (171467156, "de9392fdbf878171a429c2451d2696fd"),
    "KA15.rar": (164268273, "db518f97ba5bcaedb09c648a317431e0"),
    "KA16.rar": (167165704, "ef848f5621f9c10523c313131d1a4c21"),
    "KA22.rar": (159054470, "7a16a5bc88d5fe1d83d169f88f0709e8"),
    "KA30.rar": (163625195, "715c0cf7862a7ba83e7c6a6fb5c91a61"),
    "KB23.rar": (170933916, "bb87c72669baa9dbbefd10b5294ffcc8"),
    "KB24.rar": (186677308, "c60ce8867c824583540794ae00cce333"),
    "KB27.rar": (162452979, "965dd4af26391d7def4638c8b31a87e7"),
    "KI01.rar": (175265779, "03429a4ab5e3768b7395d1654e55bead"),
    "KI03.rar": (159217524, "26f0452f00ab698a4e657e27b7a249b3"),
    "KI04.rar": (172644279, "a5a634fcdcb33a8501e7411d30441c6d"),
    "KI05.rar": (160359281, "c777459ddc7a1d38df7155f09e0ce782"),
    "KI07.rar": (160646876, "c26144f53ebcc34562bdc2e3a0ef1087"),
    "KI08.rar": (163760131, "f546b3481ffdcd80f0d14a797db48deb"),
    "KI14.rar": (163581312, "13603834975435ca10eb08de6d1840dc"),
    "KI16.rar": (166348305, "db14eae04a213afd0d1ca99d3d850342"),
    "KI17.rar": (167363476, "d1055fe5cc44948e5d3a39f2e0db9dbe"),
    "KI18.rar": (161226797, "db5da511e9240dbc56ec1e850fd91699"),
    "KI21.rar": (164882839, "911ce3e37a86d258818e3e93274752a2"),
}

# Frozen bearing-level split (02-data.md). All records of a bearing stay together.
TRAIN_BEARINGS = (
    "K001", "K002", "K003",
    "KI01", "KI03", "KI04", "KI07", "KI14", "KI16",
    "KA01", "KA03", "KA04", "KA06", "KA15", "KA16",
)
VAL_BEARINGS = ("K004", "KI05", "KI17", "KA05", "KA22")
TEST_BEARINGS = (
    "K005", "K006",
    "KI08", "KI18", "KI21",
    "KA07", "KA09", "KA30",
)
DEV_SPEED_HELDOUT_BEARINGS = ("K004", "KI05", "KI17", "KA05", "KA22")


def verify_catalogue() -> None:
    from collections import Counter

    assert set(BEARINGS) == set(TRAIN_BEARINGS) | set(VAL_BEARINGS) | set(TEST_BEARINGS)
    assert not (set(TRAIN_BEARINGS) & set(VAL_BEARINGS))
    assert not (set(TRAIN_BEARINGS) & set(TEST_BEARINGS))
    assert not (set(VAL_BEARINGS) & set(TEST_BEARINGS))
    counts = Counter(BEARINGS[b] for b in TRAIN_BEARINGS)
    assert counts == {"normal": 3, "inner": 6, "outer": 6}, counts
    counts = Counter(BEARINGS[b] for b in VAL_BEARINGS)
    assert counts == {"normal": 1, "inner": 2, "outer": 2}, counts
    counts = Counter(BEARINGS[b] for b in TEST_BEARINGS)
    assert counts == {"normal": 2, "inner": 3, "outer": 3}, counts
    assert set(f"{b}.rar" for b in BEARINGS) <= set(ARCHIVES)


verify_catalogue()
