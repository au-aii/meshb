# meshb data v0.1

Datasets used for experiments E0-E7 (made in the cloud prototype, same seeds as the LOG).
Not code: this branch holds only data/. To get it into a checkout of main:

    git fetch origin data-v0.1
    git archive --format=zip -o data.zip origin/data-v0.1 data
    # Windows:  Expand-Archive data.zip -DestinationPath . -Force
    # mac/linux: unzip -o data.zip

train/test/ood: energy-ZZ teacher. *_w3: teacher with feature weight w = 3 (E5).
w = 10, 30, 100 teachers: python scripts/relabel.py --data data/train.npz --feature-weight W --out data/train_wW.npz
