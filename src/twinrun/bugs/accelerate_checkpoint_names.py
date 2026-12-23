"""With total_limit, automatic checkpoint names start at 0 again after a restart. The next restart then loads an old checkpoint."""
import shutil

import torch
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration

import twinrun
from twinrun.bugs import folder

LINK = "https://github.com/huggingface/accelerate/issues/4614"
SHOWS = "restart"


class Training:
    def __init__(self):
        self.folder = folder()
        project = ProjectConfiguration(self.folder, automatic_checkpoint_naming=True, total_limit=2)
        self.accelerator = Accelerator(cpu=True, project_config=project)
        model = torch.nn.Linear(6, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        self.model, self.optimizer = self.accelerator.prepare(model, optimizer)

    def step(self, batch):
        x, y = batch
        self.accelerator.backward(((self.model(x) - y) ** 2).mean())
        self.optimizer.step()
        self.optimizer.zero_grad()

    def save(self, path):                      # Accelerate picks the names; `path` keeps the folder as it was at this moment
        self.accelerator.save_state()
        shutil.copytree(self.folder, path)

    def load(self, path):
        shutil.copytree(path, self.folder, dirs_exist_ok=True)
        self.accelerator.load_state()          # "will pick up from the latest checkpoint"


def check():
    batches = [(torch.randn(4, 6), torch.randn(4, 1)) for _ in range(8)]
    return twinrun.check(Training, batches)


if __name__ == "__main__":
    print(check())
