"""Chronological, timestamp-grouped behavioral feature replay."""
# SPDX-License-Identifier: GPL-3.0-only
from collections import defaultdict, deque
import heapq
from itertools import groupby
import math

import pandas as pd

CUSTOMER_FEATURES = ['customer_count_1d', 'customer_count_7d', 'customer_mean_7d',
                     'customer_amount_ratio_7d', 'customer_gap_hours', 'customer_no_history_7d']
TERMINAL_FEATURES = ['terminal_known_count_14d', 'terminal_known_fraud_rate_14d',
                     'terminal_no_label_history_14d']
HISTORY_FEATURES = CUSTOMER_FEATURES + TERMINAL_FEATURES
DAY = 86400 * 1_000_000_000  # Nanoseconds preserve exact timestamp comparisons.


class HistoryState:
    """Score one complete timestamp group before updating observation state.

    Simulated outcomes enter a delayed queue; they cannot contribute until their
    availability time is strictly earlier than a decision. This class is replay
    logic, not an externally connected label-ingestion service.
    """

    def __init__(self, label_delay_days=7):
        if isinstance(label_delay_days, bool) or not isinstance(label_delay_days, int) or label_delay_days < 0:
            raise ValueError('Label delay must be a nonnegative integer')
        self.delay = label_delay_days * DAY
        self.customer_1d = defaultdict(deque)
        self.customer_7d = defaultdict(deque)
        self.customer_sum = defaultdict(float)
        self.customer_last = {}
        self.pending_labels = []
        self.terminal_labels = defaultdict(deque)
        self.terminal_frauds = defaultdict(int)
        self.seen_ids = set()
        self.last_group = None

    def process_group(self, group):
        """Return ID-indexed features; require one full, strictly later group."""
        if group.empty:
            raise ValueError('Empty timestamp group')
        time = pd.to_datetime(group['TX_DATETIME'])
        if time.isna().any() or time.dt.tz is not None or time.nunique() != 1:
            raise ValueError('Require one valid timezone-free timestamp per group')
        now = time.iloc[0].value
        output = self._process_rows(now, list(group.itertuples(index=False)))
        return pd.DataFrame(output, columns=['TRANSACTION_ID']+HISTORY_FEATURES).set_index('TRANSACTION_ID')

    def _process_rows(self, now, rows):
        """Shared state transition for dataframe groups and offline replay."""
        if self.last_group is not None and now <= self.last_group:
            raise ValueError('Groups must advance in time; do not split simultaneous transactions')
        ids = [row.TRANSACTION_ID for row in rows]
        if len(set(ids)) != len(ids) or self.seen_ids.intersection(ids):
            raise ValueError('Duplicate transaction ID during replay')
        if any(row.TX_FRAUD not in [0,1] for row in rows):
            raise ValueError('Require binary replay labels')
        if any(not math.isfinite(row.TX_AMOUNT) or row.TX_AMOUNT < 0 for row in rows):
            raise ValueError('Invalid transaction amount')
        if any(pd.isna(row.CUSTOMER_ID) or pd.isna(row.TERMINAL_ID) for row in rows):
            raise ValueError('Missing customer or terminal')

        while self.pending_labels and self.pending_labels[0][0] < now:
            available, _, terminal, label = heapq.heappop(self.pending_labels)
            self.terminal_labels[terminal].append((available, label))
            self.terminal_frauds[terminal] += label

        output = []
        for row in rows:
            customer, terminal = row.CUSTOMER_ID, row.TERMINAL_ID
            one, seven = self.customer_1d[customer], self.customer_7d[customer]
            while one and one[0] < now-DAY:
                one.popleft()
            while seven and seven[0][0] < now-7*DAY:
                _, old_amount = seven.popleft()
                self.customer_sum[customer] -= old_amount
            if not seven:
                self.customer_sum[customer] = 0.
            mean = self.customer_sum[customer]/len(seven) if seven else 0.
            gap = min((now-self.customer_last[customer])/(3600*1_000_000_000), 168.) if customer in self.customer_last else 168.
            known = self.terminal_labels[terminal]
            while known and known[0][0] < now-14*DAY:
                _, label = known.popleft()
                self.terminal_frauds[terminal] -= label
            output.append([row.TRANSACTION_ID, len(one), len(seven), mean,
                           row.TX_AMOUNT/(1+mean) if seven else 0., gap, int(not seven),
                           len(known), self.terminal_frauds[terminal]/len(known) if known else 0.,
                           int(not known)])

        # Update only after EVERY transaction in the timestamp group is scored.
        for row in rows:
            self.customer_1d[row.CUSTOMER_ID].append(now)
            self.customer_7d[row.CUSTOMER_ID].append((now, float(row.TX_AMOUNT)))
            self.customer_sum[row.CUSTOMER_ID] += float(row.TX_AMOUNT)
            self.customer_last[row.CUSTOMER_ID] = now
            heapq.heappush(self.pending_labels, (now+self.delay, row.TRANSACTION_ID,
                                                row.TERMINAL_ID, int(row.TX_FRAUD)))
        self.seen_ids.update(ids)
        self.last_group = now
        return output


def replay_features(frame, state=None):
    """Build offline features using exactly the same grouped state updates."""
    if state is None:
        state = HistoryState()
    work = frame.copy()
    work['TX_DATETIME'] = pd.to_datetime(work['TX_DATETIME'])
    time = work['TX_DATETIME']
    if work.empty or time.isna().any() or time.dt.tz is not None or not time.is_monotonic_increasing:
        raise ValueError('Require nonempty chronological replay')
    # Timestamp.value normalizes pandas' different datetime resolutions.
    instants = (stamp.value for stamp in time)
    output = []
    for now, members in groupby(zip(instants, work.itertuples(index=False)), key=lambda item:item[0]):
        output.extend(state._process_rows(now, [row for _,row in members]))
    return pd.DataFrame(output, columns=['TRANSACTION_ID']+HISTORY_FEATURES).set_index('TRANSACTION_ID')


def reference_features(frame, decision):
    """Independent, slow history scans for tests; fixed seven-day label delay."""
    time = pd.to_datetime(frame['TX_DATETIME'])
    now = pd.Timestamp(decision['TX_DATETIME'])
    prior = frame.loc[time < now]
    customer = prior.loc[prior['CUSTOMER_ID'] == decision['CUSTOMER_ID']]
    ct = pd.to_datetime(customer['TX_DATETIME'])
    one = customer.loc[ct >= now-pd.Timedelta(days=1)]
    seven = customer.loc[ct >= now-pd.Timedelta(days=7)]
    mean = float(seven['TX_AMOUNT'].mean()) if len(seven) else 0.
    gap = min((now-ct.max()).total_seconds()/3600, 168.) if len(customer) else 168.
    available = pd.to_datetime(prior['TX_DATETIME']) + pd.Timedelta(days=7)
    known = prior.loc[(prior['TERMINAL_ID'] == decision['TERMINAL_ID']) &
                      (available < now) & (available >= now-pd.Timedelta(days=14))]
    return pd.Series([len(one), len(seven), mean, decision['TX_AMOUNT']/(1+mean) if len(seven) else 0.,
                      gap, int(not len(seven)), len(known),
                      float(known['TX_FRAUD'].mean()) if len(known) else 0., int(not len(known))],
                     index=HISTORY_FEATURES)
