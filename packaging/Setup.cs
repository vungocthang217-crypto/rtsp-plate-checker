using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

internal static class Setup
{
    [STAThread]
    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;
        bool verify = args.Length == 1 && args[0] == "--verify";
        string temp = Path.Combine(Path.GetTempPath(), "plate-setup-" + Guid.NewGuid().ToString("N"));
        try
        {
            if (!Environment.Is64BitOperatingSystem)
                throw new InvalidOperationException("Cần Windows 64 bit.");

            Directory.CreateDirectory(temp);
            using (Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("AppPayload"))
            using (ZipArchive archive = new ZipArchive(stream, ZipArchiveMode.Read))
                archive.ExtractToDirectory(temp);

            string payload = Path.Combine(temp, "app");
            string pythonSetup = Path.Combine(temp, "python-3.12.10-amd64.exe");
            foreach (string file in new[] { pythonSetup, Path.Combine(payload, "dashboard.py"),
                     Path.Combine(payload, "requirements.txt"), Path.Combine(payload, "yolo11n.onnx"),
                     Path.Combine(payload, "appearance.py"), Path.Combine(payload, "helmet-rider.onnx"),
                     Path.Combine(payload, "plate_format.py") })
                if (!File.Exists(file)) throw new InvalidDataException("Bộ cài thiếu tệp " + Path.GetFileName(file));
            if (verify)
            {
                Console.WriteLine("PASS: extracted bundled Python, application and AI model.");
                return 0;
            }

            string home = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "RTSPPlateChecker");
            string pythonDir = Path.Combine(home, "Python312");
            string appDir = Path.Combine(home, "App");
            string python = Path.Combine(pythonDir, "python.exe");
            string envPython = Path.Combine(appDir, ".venv", "Scripts", "python.exe");

            Console.WriteLine("[1/4] Kiểm tra Python 3.12 x64");
            if (!File.Exists(python))
            {
                // Some machines already have a registered Python 3.12 installation.
                string candidate = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                                                "Programs", "Python", "Python312", "python.exe");
                if (IsPython312(candidate))
                {
                    python = candidate;
                }
                else
                {
                    Run(pythonSetup, "/quiet InstallAllUsers=0 Include_launcher=0 PrependPath=0 Include_test=0 " +
                        "Include_pip=1 Include_tcltk=1 TargetDir=" + Quote(pythonDir), temp);
                    if (!File.Exists(python) && IsPython312(candidate)) python = candidate;
                }
            }
            if (!IsPython312(python)) throw new InvalidOperationException("Chưa tìm thấy Python 3.12 x64 cùng Tkinter.");

            Console.WriteLine("[2/4] Cài tệp ứng dụng");
            CopyTree(payload, appDir);
            Console.WriteLine("[3/4] Cài thư viện nhận diện. Bước này cần Internet.");
            if (!IsPython312(envPython)) Run(python, "-m venv " + Quote(Path.Combine(appDir, ".venv")), appDir);
            Run(envPython, "-m pip install --disable-pip-version-check -r requirements.txt", appDir);
            Run(envPython, "-m pip check", appDir);
            Run(envPython, "-c \"import dashboard; from app import ObjectDetector, ROOT; " +
                "ObjectDetector(ROOT / 'yolo11n.onnx', ['CPUExecutionProvider']); print('AI model OK')\"", appDir);

            Console.WriteLine("[4/4] Tạo lối tắt");
            string startMenu = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
            Directory.CreateDirectory(startMenu);
            string launcher = Path.Combine(appDir, "start.cmd");
            string portablePath = launcher.Replace("%", "%%");
            File.WriteAllText(Path.Combine(startMenu, "RTSP Plate Checker.cmd"),
                              "@echo off\r\ncall \"" + portablePath + "\"\r\n", Encoding.Default);
            MessageBox.Show("Đã cài RTSP Plate Checker. Mở từ Start Menu hoặc thư mục:\n" + appDir,
                            "Cài đặt hoàn tất", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            if (!verify) MessageBox.Show(error.Message, "Cài đặt chưa hoàn tất", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        finally
        {
            try { if (Directory.Exists(temp)) Directory.Delete(temp, true); }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    private static string Quote(string value) { return "\"" + value + "\""; }

    private static bool IsPython312(string path)
    {
        if (!File.Exists(path)) return false;
        try
        {
            Run(path, "-c \"import sys, struct, tkinter; assert sys.version_info[:2] == (3, 12); assert struct.calcsize('P') == 8\"", Path.GetDirectoryName(path));
            return true;
        }
        catch { return false; }
    }

    private static void Run(string path, string arguments, string directory)
    {
        var info = new ProcessStartInfo(path, arguments) { WorkingDirectory = directory, UseShellExecute = false };
        using (Process process = Process.Start(info))
        {
            process.WaitForExit();
            if (process.ExitCode != 0)
                throw new InvalidOperationException(Path.GetFileName(path) + " báo lỗi " + process.ExitCode +
                    ". Xem cửa sổ cài đặt để biết chi tiết.");
        }
    }

    private static void CopyTree(string source, string target)
    {
        Directory.CreateDirectory(target);
        foreach (string file in Directory.GetFiles(source))
            File.Copy(file, Path.Combine(target, Path.GetFileName(file)), true);
        foreach (string directory in Directory.GetDirectories(source))
            CopyTree(directory, Path.Combine(target, Path.GetFileName(directory)));
    }
}
