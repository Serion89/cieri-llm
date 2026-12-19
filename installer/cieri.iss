; =============================================================================
; CIERI-1.5B SOVEREIGN FULL DESKTOP INSTALLER (INNO SETUP SCRIPT)
; Compiles to: build/Cieri-Setup.exe (Complete Offline Package With Full Trained LLM)
; =============================================================================

#define MyAppName "Cieri"
#define MyAppVersion "1.5.0"
#define MyAppPublisher "Cieri Sovereign Intelligence"
#define MyAppExeName "cieri.exe"
#define MyAppIcon "..\frontend\favicon.ico"

[Setup]
AppId={{E581373A-4D78-43B8-8BF4-2F6CBF0F0B18}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\Cieri
DefaultGroupName=Cieri
DisableProgramGroupPage=yes
OutputDir=..\build
OutputBaseFilename=Cieri-Setup
SetupIconFile={#MyAppIcon}
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\frontend\favicon.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Salivo Native Executables
Source: "..\build\cieri.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\build\server.exe"; DestDir: "{app}"; Flags: ignoreversion

; The Complete Trained 1.27 GB Neural Brain (GGUF + Tokenizer + Templates)
Source: "..\cieri_salivo_model\cieri-q6_k.gguf"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion
Source: "..\cieri_salivo_model\chat_template.jinja"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion
Source: "..\cieri_salivo_model\config.json"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion
Source: "..\cieri_salivo_model\generation_config.json"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion
Source: "..\cieri_salivo_model\tokenizer.json"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion
Source: "..\cieri_salivo_model\tokenizer_config.json"; DestDir: "{app}\cieri_salivo_model"; Flags: ignoreversion

; Frontend Assets & WebAssembly Bridge
Source: "..\frontend\*"; DestDir: "{app}\frontend"; Flags: ignoreversion recursesubdirs createallsubdirs

; Neural Engine & Python Orchestrator
Source: "..\cieri\*"; DestDir: "{app}\cieri"; Flags: ignoreversion recursesubdirs createallsubdirs

; Root configuration and scripts
Source: "..\salivo.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\scripts\*"; DestDir: "{app}\scripts"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\frontend\favicon.ico"; Comment: "Cieri Sovereign Local AI"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\frontend\favicon.ico"; Tasks: desktopicon; Comment: "Cieri Sovereign Local AI"

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
