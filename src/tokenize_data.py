from data_preparation import prepare_data
from utils.parse_data_preparation_arguments import (
    parse_data_preparation_arguments,
)


def main() -> None:
    arguments = parse_data_preparation_arguments()
    prepare_data(
        configuration_path=arguments.configuration_path,
        force=arguments.force,
    )


if __name__ == "__main__":
    main()
