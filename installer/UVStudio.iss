; Inno-Setup-Skript für UV Studio
#define AppName "UV Studio"
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6C1E2B7A-4D51-4B0E-9C3A-UVSTUDIO0001}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=UV Studio
DefaultDirName={autopf}\UV Studio
DefaultGroupName=UV Studio
UninstallDisplayIcon={app}\UVStudio.exe
OutputDir=..\dist_installer
OutputBaseFilename=UVStudio-Setup
SetupIconFile=..\uvstudio\resources\icon.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "german"; MessagesFile: "compiler:Languages\German.isl"

[Tasks]
Name: "desktopicon"; Description: "Desktop-Verknüpfung erstellen"; GroupDescription: "Zusätzliche Verknüpfungen:"

[Files]
Source: "..\dist\UVStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\UV Studio"; Filename: "{app}\UVStudio.exe"
Name: "{group}\UV Studio deinstallieren"; Filename: "{uninstallexe}"
Name: "{autodesktop}\UV Studio"; Filename: "{app}\UVStudio.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\UVStudio.exe"; Description: "UV Studio jetzt starten"; Flags: nowait postinstall skipifsilent
