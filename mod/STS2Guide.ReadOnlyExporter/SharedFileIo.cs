using System.Text;

namespace STS2Guide.ReadOnlyExporter;

/// <summary>
/// Windows-safe shared file I/O using FileShare.ReadWrite | FileShare.Delete
/// with short bounded retries so transient locks never wipe UI or drop commits.
/// </summary>
internal static class SharedFileIo
{
    private const int DefaultMaxAttempts = 3;
    private const int RetryBaseDelayMs = 8;

    internal static string ReadAllText(string path, int maxAttempts = DefaultMaxAttempts)
    {
        var attempts = Math.Max(1, maxAttempts);
        Exception? lastError = null;
        for (var attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                using var stream = new FileStream(
                    path,
                    FileMode.Open,
                    FileAccess.Read,
                    FileShare.ReadWrite | FileShare.Delete
                );
                using var reader = new StreamReader(
                    stream,
                    Encoding.UTF8,
                    detectEncodingFromByteOrderMarks: true
                );
                return reader.ReadToEnd();
            }
            catch (Exception exception) when (exception is FileNotFoundException or DirectoryNotFoundException)
            {
                throw;
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                lastError = exception;
                if (attempt < attempts)
                {
                    Thread.Sleep(RetryBaseDelayMs * attempt);
                }
            }
        }
        throw lastError!;
    }

    internal static void WriteAllTextAtomically(string path, string content, int maxAttempts = DefaultMaxAttempts)
    {
        var attempts = Math.Max(1, maxAttempts);
        var temporaryPath = $"{path}.tmp";
        Exception? lastError = null;
        for (var attempt = 1; attempt <= attempts; attempt++)
        {
            try
            {
                using (var stream = new FileStream(
                    temporaryPath,
                    FileMode.Create,
                    FileAccess.Write,
                    FileShare.Read | FileShare.Delete
                ))
                using (var writer = new StreamWriter(
                    stream,
                    new UTF8Encoding(encoderShouldEmitUTF8Identifier: false)
                ))
                {
                    writer.Write(content);
                }
                File.Move(temporaryPath, path, overwrite: true);
                return;
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
            {
                lastError = exception;
                if (attempt < attempts)
                {
                    Thread.Sleep(RetryBaseDelayMs * attempt);
                }
            }
        }
        throw lastError!;
    }
}
