
"""Isotonic regression
    1. Sort pairs by score; pairs with the same score are averaged first.
    2. Walk left to right. Whenever a value is LOWER than the one before it, merge the two blocks into 
    their weighted average. Keep merging backwards until the sequence goes up again.
    3. The result is a rising staircase. New scores are read off it.
"""

import numpy as np

# In isotonic regression, we implement the IsotonicCalibration class that fits an isotonic regression model 
# to the input scores and labels.
class IsotonicCalibration:

    def fit(self, scores, labels):
        scores = np.asarray(scores, dtype=float)
        labels = np.asarray(labels, dtype=float)
        order = np.argsort(scores, kind="stable")
        scores, labels = scores[order], labels[order]
        unique_scores, first = np.unique(scores, return_index=True)
        counts = np.diff(np.r_[first, len(scores)])
        sums = np.add.reduceat(labels, first)
        values, weights, starts, ends = [], [], [], []
        for score, total, count in zip(unique_scores, sums, counts):
            values.append(total / count)
            weights.append(count)
            starts.append(score)
            ends.append(score)
            while len(values) > 1 and values[-2] > values[-1]:
                value, weight, end = values.pop(), weights.pop(), ends.pop()
                starts.pop()
                values[-1] = (values[-1] * weights[-1] + value * weight) / (weights[-1] + weight)
                weights[-1] += weight
                ends[-1] = end
        self.step_x = np.c_[starts, ends].ravel()
        self.step_y = np.repeat(values, 2)
        keep = np.r_[True, np.diff(self.step_x) > 0]
        self.step_x, self.step_y = self.step_x[keep], self.step_y[keep]
        return self

    def predict(self, scores):
        return np.interp(np.asarray(scores, dtype=float), self.step_x, self.step_y)
