using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("Scalerina")]
[assembly: AssemblyProduct("Scalerina")]
[assembly: AssemblyVersion("0.1.0.0")]
[assembly: AssemblyFileVersion("0.1.0.0")]

internal static class ScalerinaLauncher
{
    private static string InstanceName(string folder)
    {
        string path = folder.TrimEnd(Path.DirectorySeparatorChar).ToLowerInvariant();
        using (SHA256 hash = SHA256.Create())
        {
            byte[] digest = hash.ComputeHash(Encoding.UTF8.GetBytes(path));
            return @"Local\Scalerina-" + BitConverter.ToString(digest).Replace("-", "").ToLowerInvariant();
        }
    }

    [STAThread]
    private static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try
        {
            bool created;
            using (var instance = new Mutex(false, InstanceName(root), out created))
            {
                if (!created)
                {
                    MessageBox.Show("Scalerina ist bereits geöffnet.\nScalerina is already open.",
                                    "Scalerina", MessageBoxButtons.OK, MessageBoxIcon.Information);
                    return 0;
                }
                string internalDir = Path.Combine(root, "_internal");
                string python = Path.Combine(internalDir, "runtime", "python", "pythonw.exe");
                string script = Path.Combine(internalDir, "app.py");
                if (!File.Exists(python) || !File.Exists(script))
                {
                    MessageBox.Show("Bitte die ZIP vollständig entpacken.\nExtract the entire ZIP.",
                                    "Scalerina", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    return 1;
                }

                var start = new ProcessStartInfo(python, "-E -s -B \"" + script + "\"");
                start.WorkingDirectory = root;
                start.UseShellExecute = false;
                start.CreateNoWindow = true;
                using (Process app = Process.Start(start))
                {
                    app.WaitForExit();
                    if (app.ExitCode == 0)
                        return 0;
                }
                MessageBox.Show("Scalerina konnte nicht starten. Details stehen, soweit verfügbar, in logs\\Start.log.\n" +
                                "Scalerina could not start. See logs\\Start.log for details, if available.",
                                "Scalerina", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "Scalerina", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
        return 1;
    }
}
