"""Evaluation harness (SPEC v1 sections 5-7): truth, baselines B1/B4, metrics, paired bootstrap, H1-H4, figures.

Depends on the simulator package (cascade.sim / data / scenarios / estimators) and on cascade.contract only.
It never imports the risk calculator: a calculator or agent is plugged in through cascade.contract.MethodRegistry.
"""
