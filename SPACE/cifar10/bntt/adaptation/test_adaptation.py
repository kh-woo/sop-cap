# ---------------------------------------------------------------------------------------------
# This file is from SPACE (https://github.com/ethanxyluo/SPACE, commit 950359e606ff91d64cd2741b14abb17b5c1f3723),
# Copyright (c) 2025 Ethan Xinyu LUO, MIT License (see SPACE/LICENSE and NOTICE at the repository root).
# It is redistributed unchanged except for this header.
# ---------------------------------------------------------------------------------------------
import torch
from .aug_mix32 import aug32


def einsum(hs, scale=11):
    batch_size, channels, _, _ = hs.size()
    hs = hs.view(batch_size, channels, -1)
    normalized_hs = torch.nn.functional.softmax(hs, dim=-1)
    similarity = torch.einsum('bck,dck->cbd', normalized_hs, normalized_hs)

    mask = torch.ones_like(similarity)
    mask[0].fill_diagonal_(0)
    similarity = similarity * mask
    dissimilarity = 1. - similarity

    return scale * dissimilarity.sum() / ((batch_size * (batch_size - 1)) * channels)


def adapt(model, optimizer, image, l=1, niter=1, batch_size=32):
    for _ in range(niter):
        images = [aug32(image, l) for _ in range(batch_size)]

        images = torch.stack(images).cuda()

        model.train()
        _, hiddens = model(images)
        
        loss = einsum(hiddens)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model