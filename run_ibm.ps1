$ErrorActionPreference = "Stop"
if (-not $env:IBM_QUANTUM_API_KEY) {
  $secure = Read-Host "Enter IBM Quantum API key" -AsSecureString
  $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
  try { $env:IBM_QUANTUM_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
  finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr) }
}
python run_ibm.py --scenario normal --flows 2 --k 2 --reps 1 --shots 1024
