[Setup]
AppId=ARS_Track.Windows.x64
AppName=AR:S_Track
AppVersion={#BuildVersion}
VersionInfoVersion={#BuildVersion}
VersionInfoProductTextVersion={#BuildVersion}
AppPublisher=_flatline_
DefaultDirName={localappdata}\Programs\ARS_Track
DisableDirPage=no
DefaultGroupName=ARS Track
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
SetupArchitecture=x64
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
UninstallDisplayIcon={app}\ARS_Track.exe
SetupIconFile={#PayloadDir}\camtrack\assets\ars-track.ico
OutputBaseFilename=ARS_Track-{#BuildVersion}-Windows-x64-Setup
DiskSpanning=yes
DiskSliceSize=2000000000
SlicesPerDisk=8
Compression=lzma2/fast
LZMANumBlockThreads=4
LZMABlockSize=32768
SolidCompression=yes
WizardStyle=modern
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
english.RvmModel=Download the official RVM MobileNetV3 model (15 MB, requires internet)
russian.RvmModel=Загрузить официальную модель RVM MobileNetV3 (15 МБ, нужен интернет)

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked
Name: "rvmmodel"; Description: "{cm:RvmModel}"; Flags: unchecked

[Files]
Source: "{#PayloadDir}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
Source: "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx"; \
    DestName: "rvm_mobilenetv3_fp32.onnx"; DestDir: "{app}\.runtime\models"; ExternalSize: 14975696; \
    Hash: "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828"; Flags: external download ignoreversion; Tasks: rvmmodel

[Icons]
Name: "{autoprograms}\ARS Track"; Filename: "{app}\ARS_Track.exe"; WorkingDir: "{app}"; \
    Parameters: "--projects ""{userdocs}\ARS_Track\Projects"""
Name: "{autodesktop}\ARS Track"; Filename: "{app}\ARS_Track.exe"; WorkingDir: "{app}"; \
    Parameters: "--projects ""{userdocs}\ARS_Track\Projects"""; Tasks: desktopicon

[Run]
Filename: "{app}\ARS_Track.exe"; WorkingDir: "{app}"; Parameters: "--projects ""{userdocs}\ARS_Track\Projects"""; \
    Description: "{cm:LaunchProgram,AR:S_Track}"; Flags: nowait postinstall skipifsilent
