# Minor revizyon (Aralik 2026) hesaplama kuyrugu: duzeltilmis tablolarla butun deneyler, oncelik sirasiyla.
#   1) E1 ayar asamasi (S1 -> ayar, S2 -> ayar_icon). Yalniz 6 ayar santralinin tablolarini kullanir; bu tablolar
#      kesinlestiginde baslatilir.
#   2) <Cikti>\tablolar_hazir.txt beklenir (butun tablolar yeniden kurulunca elle yazilir).
#   3) E1 ana kosu: ana (S1), ana_icon (S2).
#   4) Hakem 4.1: GRU santral basina ayar (ayni 12 aday; ayar_gru_santral + ana_gru_santral).
#   5) Hakem 4.2 / 2.3: S2d2, en iyi 4 ag kendi ayariyla + 6 referans (ayar_s2d2 + ana_s2d2); GRU dortte yoksa eklenir.
#   6) E2 (egitim_e2.ps1), E9, E3, E5, E6 aglari, E8 aglari, E10 GRU, S2B (ayar_s2b + ana_s2b).
# Islemci isleri (E6, E8, E10 referanslari) egitim_minor_islemci.ps1 ile verim cekirdeklerinde ayrica kosar.
# Baslatma (WMI, baslatan uygulamadan bagimsiz):
#   Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{ CommandLine =
#     'powershell.exe -ExecutionPolicy Bypass -WindowStyle Hidden -File "<proje>\kod\egitim_minor.ps1"' }
# Gunluk: <Cikti>\minor_zincir.txt.  Yarida kalirsa ayni komutla yeniden baslatilir; biten kosular atlanir.
param([string]$Cikti = "$env:USERPROFILE\pvbench_cikti", [int]$Isci = 7, [string]$Basla = "1")
# mantiksal islemci 4-5 (20 Kasim 2026'dan beri donanim hatasi): bu surec ve dogrudan baslattigi isler kullanmaz
[System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity = [IntPtr]4294967247
$py = "$env:USERPROFILE\.venvs\pvbench\Scripts\python.exe"
$kod = $PSScriptRoot
$gunluk = "$Cikti\minor_zincir.txt"
New-Item -ItemType Directory -Force $Cikti | Out-Null
function Yaz($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  $m" | Add-Content $gunluk -Encoding utf8 }
function Satir($klasor) {
    $n = 0; $hata = 0
    foreach ($f in Get-ChildItem "$Cikti\$klasor\metrics_w*.csv" -ErrorAction SilentlyContinue) {
        $r = @(Import-Csv $f.FullName); $n += $r.Count; $hata += @($r | Where-Object { $_.status -ne 'ok' -and $_.status -ne 'too_few_samples' }).Count
    }
    [pscustomobject]@{ n = $n; hata = $hata }
}
function Bekle {
    while (@(Get-Content "$Cikti\pid.txt" -ErrorAction SilentlyContinue | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue }).Count -gt 0) {
        Start-Sleep -Seconds 60
    }
}
function Kos([string]$ayar, [string]$ana, [string]$bilgi, [string]$model, [int]$ayarBeklenen, [int]$anaBeklenen,
             [switch]$yalnizAyar, [string]$ayarEk = "", [string]$ek = "") {
    foreach ($deneme in 1..3) {
        Yaz "$(if ($yalnizAyar) { $ayar } else { $ana }) basliyor (deneme $deneme): bilgi [$bilgi], model [$model]"
        $a = @{ Isci = $Isci; Cikti = $Cikti; Ayar = $ayar; Ana = $ana; Bilgi = $bilgi }
        if ($model) { $a.Model = $model }
        if ($ayarEk) { $a.AyarEk = $ayarEk }
        if ($ek) { $a.Ek = $ek }
        if ($yalnizAyar) { $a.YalnizAyar = $true }
        & "$kod\egitim_baslat.ps1" @a | Out-Null
        Bekle
        $sa = Satir $ayar; $sb = Satir $ana
        Yaz "durdu: $ayar $($sa.n) / $ayarBeklenen (hata $($sa.hata)), $ana $($sb.n) / $(if ($yalnizAyar) { '-' } else { $anaBeklenen }) (hata $($sb.hata))"
        if ($sa.n -ge $ayarBeklenen -and ($yalnizAyar -or $sb.n -ge $anaBeklenen)) { return }
    }
    Yaz "UYARI: $ana uc denemede tamamlanamadi; zincir siradaki adima geciyor"
}
Add-Type -Namespace Win -Name Guc -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[Win.Guc]::SetThreadExecutionState(0x80000001) | Out-Null
Set-Location $kod
$env:PYTHONIOENCODING = "utf-8"
$adim = [int]$Basla
Yaz "minor zinciri basladi (adim $adim, $Isci isci)"
Bekle

if ($adim -le 1) {
    Kos "ayar" "ana" "S1" "" 1584 0 -yalnizAyar
    Kos "ayar_icon" "ana_icon" "S2" "" 1584 0 -yalnizAyar
}
if ($adim -le 2) {
    Yaz "tablolar_hazir.txt bekleniyor"
    while (-not (Test-Path "$Cikti\tablolar_hazir.txt")) { Start-Sleep -Seconds 60 }
    Yaz "tablolar hazir: $(Get-Content "$Cikti\tablolar_hazir.txt" -TotalCount 1)"
}
if ($adim -le 3) {
    Kos "ayar" "ana" "S1" "" 1584 3050
    Kos "ayar_icon" "ana_icon" "S2" "" 1584 3050
}
if ($adim -le 4) {
    # 6 ayar santralinin GRU ayar kosulari E1'de var; kalan 19 santral icin ayni 12 aday kosulur
    $digerleri = (& $py -W ignore -c "from pvbench import dataset, features, experiment as e; p = dataset.load_plants(); pr = {n: features.protocol(dataset.load_table(n), n) for n in p.index}; t = e.tuning_plants(p, pr); print(' '.join(str(n) for n in p.index if n not in t))" 2>$null | Select-Object -Last 1).Trim()
    Yaz "GRU santral basina ayar: ayar santrali olmayan santraller [$digerleri]"
    $n = @($digerleri -split ' ').Count
    Kos "ayar_gru_santral" "ana_gru_santral" "S1 S2" "gru" ($n * 2 * 2 * 12) 500 -ayarEk "--plants $digerleri" `
        -ek "--per-plant --no-references --tuning $Cikti\ayar $Cikti\ayar_icon $Cikti\ayar_gru_santral"
}
if ($adim -le 5) {
    $secim = & $py -W ignore en_iyi_modeller.py $Cikti --expected-rows 3050 2>&1
    $secim | Add-Content $gunluk -Encoding utf8
    $modeller = "$($secim[-1])".Trim()
    $aglar = @($modeller -split ' ')
    if ($aglar.Count -ne 4) { Yaz "HATA: 4 model bekleniyordu, gelen [$modeller]; S2d2 atlandi" }
    else {
        # Hakem 4.2 en az GRU'yu istiyor: GRU ilk dorde girmediyse besinci ag olarak eklenir
        if ($aglar -notcontains "gru") { $aglar += "gru"; Yaz "GRU ilk dortte degil; S2d2'ye besinci ag olarak eklendi" }
        $n = $aglar.Count   # ayar: n x 12 aday x 6 santral x 2 ufuk; ana: 25 santral x 2 ufuk x (n x 5 tohum + 6 referans)
        Kos "ayar_s2d2" "ana_s2d2" "S2d2" ($aglar -join ' ') ($n * 144) (50 * ($n * 5 + 6))
    }
}
if ($adim -le 6) { Yaz "E2 zinciri"; & "$kod\egitim_e2.ps1" -Cikti $Cikti -Isci $Isci -IconBeklenen 3050 }
if ($adim -le 7) { Yaz "E9 zinciri"; & "$kod\egitim_e9.ps1" -Cikti $Cikti -Isci $Isci }
if ($adim -le 8) { Yaz "E3 zinciri"; & "$kod\egitim_e3.ps1" -Cikti $Cikti -Isci $Isci -OncekiPid "" }
if ($adim -le 9) { Yaz "E5 zinciri"; & "$kod\egitim_e5.ps1" -Cikti $Cikti -Isci $Isci -OncekiPid "" }
if ($adim -le 10) { Yaz "E6 aglari"; & "$kod\egitim_e6.ps1" -Cikti $Cikti -Ad e6 -Isci $Isci -OncekiPid "" }
if ($adim -le 11) {
    Yaz "E8 aglari: alt saatlik tablolar bekleniyor (egitim_minor_islemci.ps1 kurar)"
    while (-not (Test-Path "$Cikti\altsaatlik_hazir.txt")) { Start-Sleep -Seconds 60 }
    & "$kod\egitim_e8.ps1" -Cikti $Cikti -Ad e8 -Isci $Isci -OncekiPid ""
}
if ($adim -le 12) { Yaz "E10 GRU"; & "$kod\egitim_e10.ps1" -Cikti $Cikti -Ad e10 -Model gru -Isci $Isci -OncekiPid "" }
if ($adim -le 13) { Kos "ayar_s2b" "ana_s2b" "S2B" "" 1584 3050 }
Yaz "minor zinciri bitti"
