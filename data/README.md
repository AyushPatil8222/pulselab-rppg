# PulseLab Datasets

Datasets must be downloaded manually from their official sources (due to academic/data-use agreements) and placed under `data/` using the layouts below.

## 1. UBFC-rPPG (Primary)
- **Source**: https://sites.google.com/view/ybenezeth/ubfcrppg
- **Expected path**: `data/ubfc_rppg/`
- **Layout (Dataset 2)**:
  ```text
  data/ubfc_rppg/
  ├── subject1/
  │   ├── vid.avi
  │   └── ground_truth.txt
  ├── subject3/
  │   ├── vid.avi
  │   └── ground_truth.txt
  └── ...
  ```
  (`ground_truth.txt` contains 3 rows: BVP, HR in BPM, and timestamps in seconds.)

## 2. PURE (Optional)
- **Source**: https://www.tu-ilmenau.de/universitaet/fakultaeten/fakultaet-informatik-und-automatisierung/profil/institute-und-fachgebiete/institut-fuer-technische-informatik-und-ingenieurinformatik/fachgebiet-neuroinformatik-und-kognitive-robotik/data-sets-code/pulse-rate-detection-dataset-pure
- **Expected path**: `data/pure/`
- **Layout**:
  ```text
  data/pure/
  ├── 01-01/
  │   ├── 01-01.json
  │   └── 01-01/Image-*.png
  └── ...
  ```

## 3. MMPD (Optional)
- **Source**: https://github.com/McJackTang/MMPD_rPPG_dataset
- **Expected path**: `data/mmpd/`
- **Layout**:
  ```text
  data/mmpd/
  ├── subject1/
  │   └── ... (*.mat + *.avi / *.mp4)
  └── ...
  ```
