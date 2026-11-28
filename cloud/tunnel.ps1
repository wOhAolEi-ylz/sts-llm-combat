# Forward the server's vLLM port to this laptop, so run_agent.py's default --llm-url
# (http://127.0.0.1:8000/v1) reaches the model on the GPU server. Keep this window open.
#   .\cloud\tunnel.ps1 -Server root@1.2.3.4 -Port 22
param(
    [Parameter(Mandatory = $true)][string]$Server,
    [int]$Port = 22,
    [int]$LocalPort = 8000,
    [int]$RemotePort = 8000
)
ssh -N -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -L "${LocalPort}:127.0.0.1:${RemotePort}" -p $Port $Server
