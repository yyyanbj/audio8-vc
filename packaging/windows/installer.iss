; Inno Setup 6 installer script for Audio8-Speech, Audio8-RVC, and Audio8-VC (Windows x64)
; Build via:
;   ISCC.exe /DEdition=speech /DAppVersion=0.4.0 /DSourceDir=..\..\dist\Audio8-Speech /DOutputDir=..\..\dist\release /DVariant=cpu installer.iss
;   ISCC.exe /DEdition=rvc    /DAppVersion=0.4.0 /DSourceDir=..\..\dist\Audio8-RVC    /DOutputDir=..\..\dist\release /DVariant=cpu installer.iss

#ifndef Edition
  #define Edition "full"
#endif
#ifndef AppVersion
  #define AppVersion "0.4.0"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\release"
#endif
#ifndef Variant
  #define Variant "cpu"
#endif

#if Edition == "speech"
  #define AppGuid "{{9F1B8C42-6D13-4E29-A8C1-3B51E2D70A11}"
  #define AppName "Audio8-Speech"
  #define AppExeName "Audio8-Speech.exe"
  #define AppCliName "a8speech.exe"
  #define AppIconFile "assets\audio8_speech.ico"
  #define EnableA8VoiceAssoc 1
#elif Edition == "rvc"
  #define AppGuid "{{4C7D2E91-8A54-4B1F-9E62-7D30C4F81B22}"
  #define AppName "Audio8-RVC"
  #define AppExeName "Audio8-RVC.exe"
  #define AppCliName "a8rvc.exe"
  #define AppIconFile "assets\audio8_rvc.ico"
  #define EnableA8VoiceAssoc 0
#else
  #define AppGuid "{{8E9A7B35-4E81-4B66-9A2E-6F20B8A0810B}"
  #define AppName "Audio8-VC"
  #define AppExeName "Audio8-VC.exe"
  #define AppCliName "a8vc.exe"
  #define AppIconFile "assets\audio8_vc.ico"
  #define EnableA8VoiceAssoc 1
#endif

#ifndef SourceDir
  #define SourceDir "..\..\dist\" + AppName
#endif

#define AppPublisher "Audio8-VC"
#define AppURL "https://github.com/yyyanbj/audio8-vc"

[Setup]
AppId={#AppGuid}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
AllowNoIcons=yes
; Non-admin per-user install by default (no UAC needed), with option for all-users
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
#if VER >= 0x06030000
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
#else
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
#endif
CloseApplications=yes
CloseApplicationsFilter={#AppExeName},{#AppCliName}
OutputDir={#OutputDir}
OutputBaseFilename={#AppName}-{#AppVersion}-win64-{#Variant}-setup
SetupIconFile={#AppIconFile}
UninstallDisplayIcon={app}\{#AppExeName}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
#if EnableA8VoiceAssoc == 1
ChangesAssociations=yes
#else
ChangesAssociations=no
#endif
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#if FileExists(CompilerPath + "Languages\ChineseSimplified.isl")
Name: "chinesesimplified"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce
#if EnableA8VoiceAssoc == 1
Name: "associate"; Description: "Associate .a8voice voice pack files with {#AppName}"; GroupDescription: "File associations:"; Flags: checkedonce
#endif

[InstallDelete]
; Clean previous bundled runtime when switching between CPU / DirectML / CUDA builds
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; IconFilename: "{app}\{#AppExeName}"
Name: "{autoprograms}\{#AppName} (CLI Prompt)"; Filename: "{cmd}"; Parameters: "/k ""set PATH={app};%PATH%& {#AppCliName} --help"""; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

#if EnableA8VoiceAssoc == 1
[Registry]
; Register `.a8voice` double-click file association (HKA = HKCU for per-user, HKLM for all-users)
Root: HKA; Subkey: "Software\Classes\.a8voice"; ValueType: string; ValueName: ""; ValueData: "Audio8VC.VoicePack"; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Audio8VC.VoicePack"; ValueType: string; ValueName: ""; ValueData: "Audio8 Portable Voice Pack"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Audio8VC.VoicePack\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExeName},0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Audio8VC.VoicePack\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"" ""%1"""; Tasks: associate
#endif

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function IsValidWebView2Version(const Ver: String): Boolean;
begin
  Result := (Ver <> '') and (Ver <> '0.0.0.0');
end;

function HasWebView2Runtime(): Boolean;
var
  Ver: String;
begin
  Result :=
    (RegQueryStringValue(HKLM64, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and IsValidWebView2Version(Ver)) or
    (RegQueryStringValue(HKLM, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and IsValidWebView2Version(Ver)) or
    (RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', Ver) and IsValidWebView2Version(Ver));
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and (not HasWebView2Runtime()) then
  begin
    if not WizardSilent() then
    begin
      MsgBox(
        'Microsoft Edge WebView2 Runtime was not detected on this system.' + #13#10 +
        '{#AppName} will automatically fall back to your default browser, or you can install WebView2 Runtime from Microsoft for a native desktop window.',
        mbInformation, MB_OK
      );
    end;
  end;
end;
