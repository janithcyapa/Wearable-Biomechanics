# Sandbox Rules (`sandbox/`)

1. **Scripts over notebooks:** Write standalone `.py` scripts in `sandbox/` and run them directly via `python3 sandbox/<script>.py`.
2. **Terminal output:** Print concise quantitative summary tables to stdout on every run.
3. **Interactive Plotly in browser:** Generate interactive Plotly figures, save to `sandbox/<name>.html` (gitignored), and open automatically in the default browser.
4. **Pastel color palette:** Always use soft, harmonious pastel colors for fills/envelopes and clean deeper matching tones for mean/reference lines:
   - Pastel Sky: `#A2CFFE` (line `#4A90D9`)
   - Pastel Coral: `#F4A5AE` (line `#D95F76`)
   - Pastel Mint: `#98D8C8` (line `#3AA68E`)
   - Pastel Lavender: `#C3B1E1` (line `#7D63B8`)
   - Pastel Peach: `#FBD1A2` (line `#D98A3C`)
5. **Promotion workflow:** Once a snippet or method proves useful in `sandbox/`, promote it into `wearlab/` and sync `docs/`.
