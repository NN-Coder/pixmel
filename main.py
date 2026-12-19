"""Entry point for the Pixmel desktop application."""

from gui import PixmelApp


def main() -> None:
    app = PixmelApp()
    app.mainloop()


if __name__ == "__main__":
    main()
