# Examples

- `hiring_screening.py` and `travel_assistant.py` run the two built-in scenarios. They do the same as `mitigate-your-bias demo hiring_screening` and `mitigate-your-bias demo travel_assistant`, and write their reports to `examples/out/`, which git ignores.
- `sample_decisions.csv` holds 1000 rows of the synthetic hiring scenario, for trying the `run` command and the web app. It was produced with `make_hiring_screening(seed=7).to_frame().head(1000)`, rounded to four decimals.

All data in this repository is synthetic. It is generated with a fixed random seed, the bias in it is injected on purpose, and it contains no real personal data.
