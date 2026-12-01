# Security policy

## Supported versions

MitigateYourBias is in alpha. Security fixes are made for the latest release on PyPI only.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use the "Report a vulnerability" button in the Security tab of this repository to send a private report. If the button is not available, please follow the [Amadeus IT Group security policy](https://github.com/AmadeusITGroup/.github/blob/main/SECURITY.md) for how to reach the security team.

Please include the version, the steps to reproduce the problem, and what you expected to happen. We will acknowledge the report and keep you informed while we look into it.

## Data handling

The analysis runs locally and does not send data anywhere. The optional plain-language explanation is the only feature that contacts a service. It sends aggregate values (attribute names, group names, metric values and thresholds) to the Azure OpenAI deployment that you configure, and never the rows of your data. Credentials are read from environment variables or a local `.env` file, which git ignores.
