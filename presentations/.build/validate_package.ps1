$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$deckPath = 'C:\GPU_RL_Simulator\presentations\output\GPU_Robot_Training_Project.pptx'
$archive = [System.IO.Compression.ZipFile]::OpenRead($deckPath)
$names = @{}
$documents = @{}
try {
    foreach ($entry in $archive.Entries) {
        if ($names.ContainsKey($entry.FullName)) { throw "Duplicate package entry" }
        $names[$entry.FullName] = $true
        $reader = New-Object System.IO.StreamReader($entry.Open())
        try { $content = $reader.ReadToEnd() } finally { $reader.Dispose() }
        $document = New-Object System.Xml.XmlDocument
        $document.XmlResolver = $null
        $document.LoadXml($content)
        $documents[$entry.FullName] = $document
    }
    foreach ($entryName in $documents.Keys) {
        if ($entryName.EndsWith('.rels')) {
            $document = $documents[$entryName]
            if ($entryName -eq '_rels/.rels') { $baseDir = '' }
            else { $baseDir = $entryName.Substring(0, $entryName.LastIndexOf('/_rels/')) + '/' }
            foreach ($rel in $document.DocumentElement.ChildNodes) {
                if ($rel.GetAttribute('TargetMode') -eq 'External') { continue }
                $base = New-Object System.Uri("https://package.local/$baseDir")
                $resolved = New-Object System.Uri($base, $rel.GetAttribute('Target'))
                $target = $resolved.AbsolutePath.TrimStart('/')
                if (-not $names.ContainsKey($target)) { throw "Missing relationship target: $target" }
            }
        }
    }
    $presentation = $documents['ppt/presentation.xml']
    $nsm = New-Object System.Xml.XmlNamespaceManager($presentation.NameTable)
    $nsm.AddNamespace('p', 'http://schemas.openxmlformats.org/presentationml/2006/main')
    $count = $presentation.SelectNodes('//p:sldId', $nsm).Count
    if ($count -ne 13) { throw "Slide count mismatch: $count" }
    $expected = @('Title','Team Members','Introduction','Problem statement','Motivation','Existing system','Drawbacks','Proposed system','Block Diagram','Requirements','Methodology / Models','Conclusion','References')
    $tables = 0
    $connectors = 0
    for ($index=1; $index -le 13; $index++) {
        $slide = $documents["ppt/slides/slide$index.xml"]
        $ns = New-Object System.Xml.XmlNamespaceManager($slide.NameTable)
        $ns.AddNamespace('p', 'http://schemas.openxmlformats.org/presentationml/2006/main')
        $ns.AddNamespace('a', 'http://schemas.openxmlformats.org/drawingml/2006/main')
        if ($slide.SelectSingleNode('//p:cSld', $ns).GetAttribute('name') -ne $expected[$index-1]) { throw "Title order mismatch" }
        $ids = @($slide.SelectNodes('//p:cNvPr', $ns) | ForEach-Object { $_.GetAttribute('id') })
        if (@($ids | Select-Object -Unique).Count -ne $ids.Count) { throw "Duplicate slide shape id" }
        $tables += $slide.SelectNodes('//a:tbl', $ns).Count
        $connectors += $slide.SelectNodes('//p:cxnSp', $ns).Count
    }
    $result = [ordered]@{package_entries=$names.Count;well_formed_xml=$documents.Count;slides=$count;slide_order='passed';internal_relationships='passed';native_tables=$tables;native_connectors=$connectors;powerpoint_application_opened=$false;preview_method='same positioned slide objects rendered with bundled Sharp';artifact_tool_available=$false}
    $result | ConvertTo-Json | Set-Content -LiteralPath 'C:\GPU_RL_Simulator\presentations\.build\package-validation.json' -Encoding UTF8
    $result | ConvertTo-Json
} finally { $archive.Dispose() }