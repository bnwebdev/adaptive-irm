from pytorch_lightning import Callback


class PrintCallback(Callback):
    def on_train_start(self, trainer, lightning_module) -> None:
        print("Training started")

    def on_train_end(self, trainer, lightning_module) -> None:
        print("Training ended")
