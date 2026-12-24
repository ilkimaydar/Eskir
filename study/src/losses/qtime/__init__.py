"""Deciding at question time which memories are outdated, with a limit on lost evidence.

pairs   which older and newer statements are compared, at question time and at write time
rules   scores without a language model
judge   a small open model compares one pair and returns the log-odds of "yes"
limit   critical score of a question, conformal threshold, folds
reader  what an outdated and a missing statement cost a reader; break-even purity; predicted change of accuracy
study   the steps from dialogues to contexts, used by the notebooks
"""
