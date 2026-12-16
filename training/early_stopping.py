import torch


class EarlyStopping:

    def __init__(
        self,
        patience=3,
        mode="max",
        save_path="checkpoints/best_model.pt"
    ):

        self.patience = patience
        self.mode = mode
        self.save_path = save_path

        self.counter = 0

        self.best_score = None

        self.early_stop = False

    def __call__(
        self,
        score,
        model
    ):

        if self.best_score is None:

            self.best_score = score

            torch.save(
                model.state_dict(),
                self.save_path
            )

            return

        improved = (
            score > self.best_score
            if self.mode == "max"
            else score < self.best_score
        )

        if improved:

            self.best_score = score

            self.counter = 0

            torch.save(
                model.state_dict(),
                self.save_path
            )

        else:

            self.counter += 1

            print(
                f"EarlyStopping: {self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:

                self.early_stop = True