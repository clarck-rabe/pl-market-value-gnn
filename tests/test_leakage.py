import torch
from torch_geometric.data import Data

from pmv.eval_original import TARGET_FEATURE_COL, drop_target_feature


def test_drop_target_feature_removes_only_the_target_column():
    x = torch.tensor([[1990.0, 5e6, 2.0, 0.0], [0.0, 0.0, 0.0, 42.0]])
    data = drop_target_feature(Data(x=x.clone()))
    assert data.x.shape == (2, 3)
    assert not torch.any(data.x == 5e6)
    assert torch.equal(data.x[:, 0], x[:, 0])
    assert TARGET_FEATURE_COL == 1
