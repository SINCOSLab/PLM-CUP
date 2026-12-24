import torch
import torch.nn as nn


class SpatioTemporalEmbedding(nn.Module):
    def __init__(self, time, features, dropout=0.1):
        super(SpatioTemporalEmbedding, self).__init__()
        self.time = time
        self.time_day = nn.Parameter(torch.empty(time, features))
        nn.init.xavier_uniform_(self.time_day)

        self.time_week = nn.Parameter(torch.empty(7, features))
        nn.init.xavier_uniform_(self.time_week)

    def forward(self, x):
        day_emb = x[..., 1]
        day_index = (day_emb[:, -1, :] * self.time).clamp(0, self.time - 1).long()
        time_day = self.time_day[day_index].transpose(1, 2).unsqueeze(-1)

        week_emb = x[..., 2]
        week_index = week_emb[:, -1, :].clamp(0, 6).long()
        time_week = self.time_week[week_index].transpose(1, 2).unsqueeze(-1)

        return time_day + time_week
