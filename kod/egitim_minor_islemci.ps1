# Minor revizyon: yalniz islemci kullanan referans kosulari (verim cekirdekleri), GPU kuyruguyla (egitim_minor.ps1) ayni anda.
#   1) E1 ana kosusu (ana_icon) bitene kadar bekler.
#   2) E6 ve E10 referanslari (egitim_e6.ps1 -Verim, egitim_e10.ps1 -Verim).
#   3) Alt saatlik tablolar (python -m pvbench.resolution --build) -> <Cikti>\altsaatlik_hazir.txt
#   4) ayar_e2 secimi (E2 zinciri) hazir olunca E8 referanslari (egitim_e8.ps1 -Verim).
# Gunluk: <Cikti>\minor_islemci.txt
param([string]$Cikti = "$env:USERPROFILE\pvbench_cikti", [int]$Isci = 7)
# mantiksal islemci 4-5 (20 Kasim 2026'dan beri donanim hatasi): bu surec ve dogrudan baslattigi isler kullanmaz
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]4294967247
$py = "$env:USERPROFILE\.venvs\pvbench\Scripts\python.exe"
$kod = $PSScriptRoot
$gunluk = "$Cikti\minor_islemci.txt"
function Yaz($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Add-Content $gunluk -Encoding utf8 }
function Satir($klasor) {
    $n = 0
    foreach ($f in Get-ChildItem "$Cikti\$klasor\metrics_w*.csv" -ErrorAction SilentlyContinue) { $n += @(Import-Csv $f.FullName).Count }
    $n
}
Add-Type -Namespace Win -Name Guc -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Guc]::SetThreadExecutionState(0x80000001) | Out-Null
Set-Location $kod
$env:PYTHONIOENCODING = "utf-8"
Yaz "islemci zinciri basladi; ana_icon (3050 satir) bekleniyor"
while ((Satir "ana_icon") -lt 3050) { Start-Sleep -Seconds 300 }
Yaz "E6 referanslari"
& "$kod\egitim_e6.ps1" -Cikti $Cikti -Ad e6_ref -Model "ridge lightgbm" -Isci $Isci -Verim -OncekiPid ""
Yaz "E10 referanslari"
& "$kod\egitim_e10.ps1" -Cikti $Cikti -Ad e10_ref -Isci $Isci -Verim -OncekiPid ""
Yaz "alt saatlik tablolar kuruluyor"
& $py -W ignore -m pvbench.resolution --build 2>&1 | Add-Content $gunluk -Encoding utf8
if ($LASTEXITCODE -eq 0) { "kuruldu $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content "$Cikti\altsaatlik_hazir.txt" }
else { Yaz "HATA: alt saatlik tablolar kurulamadi" }
Yaz "E8 referanslari: ayar_e2\selected.csv bekleniyor"
while (-not (Test-Path "$Cikti\ayar_e2\selected.csv")) { Start-Sleep -Seconds 300 }
& "$kod\egitim_e8.ps1" -Cikti $Cikti -Ad e8_ref -Model "persistence smart_persistence ridge lightgbm" -Isci $Isci -Verim -OncekiPid ""
Yaz "islemci zinciri bitti"
