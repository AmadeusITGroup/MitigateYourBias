# Quick start

Five steps, about five minutes.

1. Install it. Python 3.10 or newer.

   ```bash
   pip install MitigateYourBias
   ```

2. Run the hiring demo.

   ```bash
   mitigate-your-bias demo
   ```

   You get before and after numbers in the terminal, and a report in `./mitigate_report/`.

3. Try the second example, the travel assistant.

   ```bash
   mitigate-your-bias demo travel_assistant
   ```

4. Use your own CSV. It needs a 0/1 outcome column, one or more protected columns, and some numeric feature columns.

   ```bash
   mitigate-your-bias run --input decisions.csv --label y_true --sensitive sex,age_group
   ```

   A sample file is in `examples/sample_decisions.csv` if you cloned the repo.

5. Open the app.

   ```bash
   mitigate-your-bias app
   ```

Want a plain-language summary? Copy `.env.example` to `.env`, fill in the Azure OpenAI settings, and add `--explain` to any `demo` or `run`. Without the settings it just skips that part.
