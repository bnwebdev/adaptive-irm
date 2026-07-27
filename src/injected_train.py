from utils.parse_training_arguments import parse_training_arguments


def main() -> None:
    arguments = parse_training_arguments()

    from training.train import train

    train(arguments.configuration_path)


if __name__ == "__main__":
    main()
