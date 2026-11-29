# ⚡ Hybrid Battery Fault Isolator

Original Goal: Separate harmless winter electrochemistry and a weak 12V AGM wake-up, from true high-voltage cell-group degradation. Additionally incorporate an AI/ML model able to categorize the severity of the cell in-balance or possible failure.

## Run it

```bat
start-docker.cmd          :: builds + starts both containers, opens the dashboard
stop-docker.cmd
```

- Dashboard: http://127.0.0.1:5173 (upload a FORScan `.csv`, or use the simulate buttons)
- API docs: http://127.0.0.1:8000/docs

Manual: `docker compose build && docker compose up -d --force-recreate`

## More details wil be added.
