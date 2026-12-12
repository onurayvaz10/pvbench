# Egitimi bagimsiz arka plan surecleri olarak baslatir (baslatan pencere ya da uygulama kapansa da surer).
#   Asama 1 (ayar): dogrulama kumesinde hiperparametre aramasi  -> <Cikti>\<Ayar>
#   Asama 2 (ana) : ana kiyas, secilen ayarlarla, 5 tohum         -> <Cikti>\<Ana>
# Yarida kalirsa ayni komutla yeniden calistirin; biten kosular atlanir.
# Durdurmak icin:  Get-Content <Cikti>\pid.txt | ForEach-Object { taskkill /PID $_ /T /F }
#
# E1, S1 ve best_match duyarlilik kumesi S2B:  egitim_baslat.ps1 -Bilgi "S1 S2B"
# E1, S2 (ICON girdisi):                       egitim_baslat.ps1 -Ayar ayar_icon -Ana ana_icon -Bilgi S2
# (Kayitli `ana` kosusunda best_match sonuclari eski adlariyla "S2" diye durur; sonuc_tablolari.py onlari S2B yapar.)
param(
    [int]$Isci = 7,
    [string]$Cikti = "$env:USERPROFILE\pvbench_cikti",
    [int]$Deneme = 12,
    [int]$Tohum = 5,
    [string]$Ayar = "ayar",
    [string]$Ana = "ana",
    [string]$Bilgi = "",         # bos: kodun varsayilani (S1 S2); ornek: "S2" ya da "S0 S3"
    [string]$Model = "",         # bos: 11 modelin hepsi; ornek: "gru cnn_lstm tcn transformer"
    [string]$Ufuk = "",          # bos: 1 ve 24 saat; ornek: "2 3 6 12 18"
    [string]$Ek = "",            # ana asamaya eklenecek secenekler; ornek: "--match-params 50000 --no-references"
    [switch]$AyarYok,            # ayar asamasi kosulmaz; <Ayar> klasorundeki hazir secim (selected.csv) kullanilir
    [switch]$YalnizAyar,         # yalniz ayar asamasi kosulur (ana asama sonra ayni komutla, bu anahtar olmadan)
    [string]$AyarEk = "",        # ayar asamasina eklenecek secenekler; ornek: "--plants 1 2 3"
    [int]$EkIsci = 0,            # verimli (E) cekirdeklerde calisan ek isciler; her biri 4 E-cekirdege baglanir (en cok 4)
    [switch]$YalnizEk,           # calisan bir kosuya yalniz ek iscileri ekler (is paylasim kayitlari silinmez)
    [int[]]$Atla = @(2, 10)      # kullanilmayan isci numaralari: isci 2 (ve 10) mantiksal islemci 4-5'e baglanir;
                                 # bu islemciler 20 Kasim 2026'dan beri donanim hatasi kaydediyor
)
if ($EkIsci -gt 4) { throw "EkIsci en cok 4 olabilir (16 verimli cekirdek / 4)" }
# Performans cekirdegi iscileri: 0'dan baslayan, $Atla'da olmayan ilk $Isci numara (isci k -> islemci 2(k mod 8), +1)
$pcIds = @(0..7 | Where-Object { $Atla -notcontains $_ -and $Atla -notcontains ($_ + 8) } | Select-Object -First $Isci)
if ($pcIds.Count -lt $Isci) { throw "en cok $($pcIds.Count) performans cekirdegi iscisi kullanilabilir (-Atla: $($Atla -join ', '))" }
# Ek isciler (verimli cekirdekler, PVBENCH_AFFINITY ile baglanir): 8'den baslayan, $Atla'da olmayan numaralar
$ekIds = @(8..15 | Where-Object { $Atla -notcontains $_ } | Select-Object -First $EkIsci)
$py = "$env:USERPROFILE\.venvs\pvbench\Scripts\python.exe"
$kod = $PSScriptRoot
$bilgi = if ($Bilgi) { " --info $Bilgi" } else { "" }
if ($Model) { $bilgi += " --models $Model" }
if ($Ufuk) { $bilgi += " --horizons $Ufuk" }
if ($AyarYok -and -not (Test-Path "$Cikti\$Ayar\selected.csv")) { throw "-AyarYok icin $Cikti\$Ayar\selected.csv gerekli" }
New-Item -ItemType Directory -Force "$Cikti\$Ayar", "$Cikti\$Ana" | Out-Null
if (-not $YalnizEk) {
    Remove-Item "$Cikti\$Ana\claims" -Recurse -Force -ErrorAction SilentlyContinue
    if (-not $AyarYok) { Remove-Item "$Cikti\$Ayar\claims" -Recurse -Force -ErrorAction SilentlyContinue }
}
$pids = @()
$gizli = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
$isciler = if ($YalnizEk) { $ekIds } else { $pcIds + $ekIds }
foreach ($i in $isciler) {
    $gunluk = "$Cikti\isci_$i.txt"
    $betik = "$Cikti\isci_$i.cmd"
    $satirlar = @("@echo off", "set PYTHONIOENCODING=utf-8", "cd /d `"$kod`"")
    # ek isciler: mantiksal islemci 16-31 (verimli cekirdekler), dorderli gruplar
    $ekSira = [array]::IndexOf($ekIds, $i)
    if ($ekSira -ge 0) { $satirlar += "set PVBENCH_AFFINITY={0:X}" -f ([int64]0xF -shl (16 + 4 * $ekSira)) }
    if (-not $AyarYok) {
        $satirlar += "`"$py`" -W ignore -m pvbench.experiment --stage tune --out `"$Cikti\$Ayar`" --trials $Deneme$bilgi$(if ($AyarEk) { " $AyarEk" }) --worker $i >> `"$gunluk`" 2>&1"
        $satirlar += "if errorlevel 1 exit /b 1"
    }
    if (-not $YalnizAyar) {
        $satirlar += "`"$py`" -W ignore -m pvbench.experiment --stage main --out `"$Cikti\$Ana`" --tuning `"$Cikti\$Ayar`" --trials $Deneme --seeds $Tohum$bilgi$(if ($Ek) { " $Ek" }) --worker $i >> `"$gunluk`" 2>&1"
    }
    $satirlar | Set-Content $betik -Encoding ascii
    # WMI ile baslatilir: surec, baslatan uygulamanin alt sureci OLMAZ; Start-Process ile baslatilan isciler
    # baslatan uygulama kapaninca onunla birlikte kapanir.
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = "cmd.exe /c `"$betik`""; CurrentDirectory = $kod; ProcessStartupInformation = $gizli }
    if ($r.ReturnValue -ne 0) { throw "isci $i baslatilamadi (WMI donus degeri $($r.ReturnValue))" }
    $pids += $r.ProcessId
    Start-Sleep -Seconds 3
}
if ($YalnizEk) { $pids | Add-Content "$Cikti\pid.txt" } else { $pids | Set-Content "$Cikti\pid.txt" }
"Baslatildi: $(@($pids).Count) isci, PID: $($pids -join ', ')"
