# SPDX-License-Identifier: GPL-3.0-only
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator
import pandas as pd

Identifier = Annotated[int, Field(strict=True,ge=0)]


def naive_timestamp(value):
    if not isinstance(value,str):
        raise ValueError('Use an ISO calendar timestamp string')
    result = datetime.fromisoformat(value)
    if result.tzinfo is not None:
        raise ValueError('Use timezone-free simulated timestamps')
    try:
        pd.Timestamp(result).value
    except (ValueError,OverflowError) as exc:
        raise ValueError('Timestamp is outside the supported nanosecond range') from exc
    return result


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Transaction(Input):
    transaction_id: Identifier
    timestamp: datetime
    customer_id: Identifier
    terminal_id: Identifier
    amount: Annotated[float, Field(strict=True,ge=0,allow_inf_nan=False)]
    _timestamp = field_validator('timestamp',mode='before')(naive_timestamp)


class ScoreRequest(Input):
    request_id: Annotated[str, Field(min_length=1,max_length=100)]
    transactions: Annotated[list[Transaction], Field(min_length=1,max_length=256)]


class Outcome(Input):
    transaction_id: Identifier
    is_fraud: Annotated[int, Field(strict=True,ge=0,le=1)]


class LabelRequest(Input):
    request_id: Annotated[str, Field(min_length=1,max_length=100)]
    observed_at: datetime
    outcomes: Annotated[list[Outcome], Field(min_length=1,max_length=256)]
    _timestamp = field_validator('observed_at',mode='before')(naive_timestamp)
