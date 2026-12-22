"""TransE written out by hand (Bordes et al., 2013).

A true triple (h, r, t) should satisfy h + r = t, so its score is -|h + r - t|.
Training pushes each true triple's distance at least `margin` below that of a
corrupted copy with one end swapped for a random entity.
"""

import math

import torch

from apt_next_step.embed import NEXT, Scorer


def corrupt(batch, n_entities, generator):
    """Swap the head or the tail of each row (even odds) for a different entity."""
    bad = batch.clone()
    side = torch.where(torch.rand(len(batch), generator=generator) < 0.5, 0, 2)
    rows = torch.arange(len(batch))
    original = batch[rows, side]
    pick = torch.randint(0, n_entities - 1, (len(batch),), generator=generator)
    bad[rows, side] = pick + (pick >= original)  # skip the original id
    return bad


def fit_transe(triples, seed, dim=32, epochs=300, margin=1.0, lr=0.01, norm=1):
    entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
    relations = sorted({r for _, r, _ in triples})
    e_id = {e: i for i, e in enumerate(entities)}
    r_id = {r: i for i, r in enumerate(relations)}
    pos = torch.tensor([[e_id[h], r_id[r], e_id[t]] for h, r, t in triples])

    generator = torch.Generator().manual_seed(seed)
    bound = 6 / math.sqrt(dim)
    E = torch.empty(len(entities), dim).uniform_(-bound, bound, generator=generator)
    R = torch.empty(len(relations), dim).uniform_(-bound, bound, generator=generator)
    R = torch.nn.functional.normalize(R, dim=1)
    E.requires_grad_(), R.requires_grad_()
    optimizer = torch.optim.Adam([E, R], lr=lr)

    def distance(x):
        return (E[x[:, 0]] + R[x[:, 1]] - E[x[:, 2]]).norm(p=norm, dim=1)

    for _ in range(epochs):
        with torch.no_grad():
            E.copy_(torch.nn.functional.normalize(E, dim=1))
        neg = corrupt(pos, len(entities), generator)
        loss = torch.relu(margin + distance(pos) - distance(neg)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        E_final = torch.nn.functional.normalize(E, dim=1)
        step = R[r_id[NEXT]]

    def score_tails(head):
        return (-(E_final[head] + step - E_final).norm(p=norm, dim=1)).tolist()

    return Scorer(e_id, score_tails)
