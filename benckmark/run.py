"""Run the same checkpoint benchmark used by the WebUI from the command line."""
from src.cli.main import main

if __name__ == "__main__":
    import sys
    main(["eval", *sys.argv[1:]])
