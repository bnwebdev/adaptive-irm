from training.train import train
from utils.parse_training_arguments import parse_training_arguments


def main() -> None:
    arguments = parse_training_arguments()
    train(arguments.configuration_path)


if __name__ == "__main__":
    main()
