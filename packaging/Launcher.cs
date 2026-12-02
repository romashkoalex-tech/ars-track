using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    // Forward the original command line intact, including quoted Unicode project paths.
    private static string ArgumentsAfterExecutable()
    {
        string command = Environment.CommandLine.TrimStart();
        bool quoted = false;
        for (int i = 0; i < command.Length; i++)
        {
            if (command[i] == '"') quoted = !quoted;
            if (!quoted && Char.IsWhiteSpace(command[i])) return command.Substring(i);
        }
        return String.Empty;
    }

    [STAThread]
    private static int Main()
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(root, @".runtime\app\pythonw.exe");
        bool sourceCheckout = !File.Exists(python);
        if (sourceCheckout) python = Path.Combine(root, @".runtime\venv\Scripts\pythonw.exe");
        try
        {
            if (!File.Exists(python))
                throw new FileNotFoundException("Extract the complete Windows ZIP before starting AR:S_Track.");
            var start = new ProcessStartInfo(python, "-X utf8 -m camtrack" + ArgumentsAfterExecutable());
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            if (sourceCheckout)
                start.EnvironmentVariables["PYTHONPATH"] = root + Path.PathSeparator + Environment.GetEnvironmentVariable("PYTHONPATH");
            using (Process child = Process.Start(start)) { }
            return 0;
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "AR:S_Track", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
