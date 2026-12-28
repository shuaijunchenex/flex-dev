from enum import Enum

'''
' How the rear (server side) model state evolves across client visits
'''

class ERearMode(str, Enum):

    shared = "shared"
    private_adapter = "private_adapter"
    round_average = "round_average"

    __str__ = str.__str__
    __format__ = str.__format__


'''
' How the rear optimizer slots are kept across client visits
'''

class ERearHistory(str, Enum):

    shared = "shared"
    per_client = "per_client"
    reset_on_switch = "reset_on_switch"

    __str__ = str.__str__
    __format__ = str.__format__


'''
' How the client front weights are synchronized after a round
'''

class EFrontSyncMethod(str, Enum):

    local = "local"
    fedavg = "fedavg"
    factor_avg = "factor_avg"
    rbla_plus = "rbla_plus"

    __str__ = str.__str__
    __format__ = str.__format__


'''
' What the client uploads, and how often
'''

class EUploadScheme(str, Enum):

    frozen_once = "frozen_once"                   # frozen front, cut features uploaded once
    raw_once = "raw_once"                         # compressed raw images uploaded once
    trainable_per_round = "trainable_per_round"   # trainable front, cut activations every epoch

    __str__ = str.__str__
    __format__ = str.__format__


'''
' How cut activations (and their gradients) are compressed every round
'''

class ECutCompressor(str, Enum):

    none = "none"
    quant = "quant"
    rand_topk = "rand_topk"
    rand_topk_eq7 = "rand_topk_eq7"
    channel = "channel"

    __str__ = str.__str__
    __format__ = str.__format__


'''
' SFL trainer implementations created by SflTrainerFactory
'''

class ESflTrainerType(str, Enum):

    frozen_cached = "frozen_cached"
    raw_image = "raw_image"
    split_round = "split_round"
    split_local = "split_local"

    __str__ = str.__str__
    __format__ = str.__format__
