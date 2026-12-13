"""Frozen ensemble settings used for the submitted predictions.

Scales retain their full precision. A retraining run writes its own copy next to
the new weights; --src always selects settings and weights from the same folder.
"""

CONFIG = {'retrieval': {'name': 'hybrid',
               'models': ['deep', 'xendcg'],
               'scale': {'deep': 2.013629913330078,
                         'mlp': 2.1336867809295654,
                         'xendcg': 0.08595898641335949,
                         'yeti': 1.450589018529987}},
 'ranking': {'name': 'with_prior_pairwise',
             'models': ['pre', 'deep', 'yeti'],
             'scale': {'deep': 1.3994433879852295,
                       'mlp': 1.7632497549057007,
                       'xendcg': 0.12590773493017504,
                       'yeti': 1.32319474890404,
                       'pre': 1.0228844790625857}},
 'development_day': 2}
