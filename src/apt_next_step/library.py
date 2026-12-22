"""The same models from PyKEEN, trained like the hand-written TransE.

Every model gets the same loss (margin ranking, margin 1), one uniformly corrupted
negative per true triple, Adam, and full-batch training, so differences come from
the model and not the training setup. RotatE's usual self-adversarial loss is left
for stage 5, where hard negatives are tested on their own.
"""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from pykeen.losses import MarginRankingLoss
from pykeen.models import RotatE, TransE
from pykeen.training import SLCWATrainingLoop, training_loop
from pykeen.triples import TriplesFactory

from apt_next_step.embed import NEXT, Scorer

logging.getLogger("pykeen").setLevel(logging.ERROR)
MODELS = {"TransE": (TransE, {"scoring_fct_norm": 1}), "RotatE": (RotatE, {})}


def fit_library(name):
    model_class, extra = MODELS[name]

    def fit(triples, seed, dim=32, epochs=300, margin=1.0, lr=0.01):
        torch.manual_seed(seed)
        factory = TriplesFactory.from_labeled_triples(np.array(triples, dtype=str))
        model = model_class(
            triples_factory=factory,
            embedding_dim=dim,
            loss=MarginRankingLoss(margin=margin),
            random_seed=seed,
            **extra,
        )
        loop = SLCWATrainingLoop(model=model, triples_factory=factory, optimizer=torch.optim.Adam(model.parameters(), lr=lr))
        # PyKEEN runs a full garbage collection every epoch, which is 96% of the time
        # on a graph this small. Skipping it changes no numbers.
        with patch.object(training_loop, "gc", SimpleNamespace(collect=lambda: 0)):
            loop.train(triples_factory=factory, num_epochs=epochs, batch_size=factory.num_triples, use_tqdm=False)
        model.eval()
        step = factory.relation_to_id[NEXT]

        def score_tails(head):
            with torch.no_grad():
                return model.score_t(torch.tensor([[head, step]]))[0].tolist()

        return Scorer(dict(factory.entity_to_id), score_tails)

    return fit
