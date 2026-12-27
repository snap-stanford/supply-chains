import torch


def normalize_edge_features(msg, train_mask):
    """Log-scale edge features, fitting the zero replacement and scale on training rows."""
    train_mask = train_mask.to(msg.device)
    train = msg[train_mask]
    if not train.size(0):
        raise ValueError("Cannot normalize edge features without training events")
    if not torch.isfinite(msg).all() or (msg < 0).any():
        raise ValueError("Edge features must be finite and non-negative")

    # Replace zeros only. Positive future amounts may be smaller than any seen in training.
    floor = train.masked_fill(train == 0, float('inf')).amin(dim=0)
    floor = floor.masked_fill(floor.isinf(), 1)  # log(1) = 0 for an all-zero feature
    logged = torch.where(msg == 0, floor, msg).log()
    std, mean = torch.std_mean(logged[train_mask], dim=0, unbiased=train.size(0) > 1)
    std = std.masked_fill(std == 0, 1)
    # Column zero stores the amount used for inventory caps and forecasts.
    return (logged - mean) / std, mean[0], std[0]
