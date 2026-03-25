from src.data_generation import main as generate_main
from src.feature_engineering import main as features_main
from src.train import main as train_main
from src.predict import main as predict_main


def main():
    print('Step 1/4: Generating EEG windows...')
    generate_main()
    print('Step 2/4: Extracting EEG features...')
    features_main()
    print('Step 3/4: Training cognitive-state model...')
    train_main()
    print('Step 4/4: Generating predictions and reports...')
    predict_main()
    print('Pipeline completed successfully.')


if __name__ == '__main__':
    main()
