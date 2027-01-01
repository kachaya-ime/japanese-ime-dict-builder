package ime.engine

import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteDoneException
import android.database.sqlite.SQLiteStatement
import java.io.BufferedOutputStream
import java.io.Closeable
import java.io.File
import java.io.FileNotFoundException
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.GZIPInputStream

/**
 * `android.database.sqlite.SQLiteDatabase` を [SqliteConnection] へ適合させる薄いアダプタ（`minSdk 25+`）。
 * 外部ライブラリ（Room 等）や JNI は一切不要。
 */
class AndroidSqliteConnection private constructor(
    private val db: SQLiteDatabase,
) : SqliteConnection {

    private class AndroidCursor(private val cursor: Cursor) : SqliteCursor {
        override fun moveToNext(): Boolean = cursor.moveToNext()
        override fun getString(columnIndex: Int): String = cursor.getString(columnIndex) ?: ""
        override fun getLong(columnIndex: Int): Long = cursor.getLong(columnIndex)
        override fun getDouble(columnIndex: Int): Double = cursor.getDouble(columnIndex)
        override fun close() = cursor.close()
    }

    private class AndroidLongQuery(private val stmt: SQLiteStatement) : SqliteLongQuery {
        override fun queryForStringArg(arg1: String): Long? {
            stmt.clearBindings()
            stmt.bindString(1, arg1)
            return try {
                stmt.simpleQueryForLong()
            } catch (_: SQLiteDoneException) {
                null
            }
        }

        override fun queryForTwoLongArgs(arg1: Long, arg2: Long): Long? {
            stmt.clearBindings()
            stmt.bindLong(1, arg1)
            stmt.bindLong(2, arg2)
            return try {
                stmt.simpleQueryForLong()
            } catch (_: SQLiteDoneException) {
                null
            }
        }

        override fun close() {
            stmt.close()
        }
    }

    override fun rawQuery(sql: String, selectionArgs: Array<String>?): SqliteCursor =
        AndroidCursor(db.rawQuery(sql, selectionArgs))

    override fun prepareLongQuery(sql: String): SqliteLongQuery =
        AndroidLongQuery(db.compileStatement(sql))

    override fun close() {
        db.close()
    }

    companion object {
        private const val DEFAULT_MMAP_SIZE_BYTES = 134_217_728L // 128 MB
        private const val DEFAULT_CACHE_SIZE_KB = -16_384 // 16 MB page cache

        fun openReadOnly(
            dbFile: File,
            mmapSizeBytes: Long = DEFAULT_MMAP_SIZE_BYTES,
            cacheSizeKb: Int = DEFAULT_CACHE_SIZE_KB,
        ): AndroidSqliteConnection {
            val db = SQLiteDatabase.openDatabase(
                dbFile.absolutePath,
                null,
                SQLiteDatabase.OPEN_READONLY,
            )
            // Enable memory-mapped I/O and larger page cache for fast read-only B-Tree lookups.
            try {
                if (mmapSizeBytes > 0L) {
                    db.rawQuery("PRAGMA mmap_size = $mmapSizeBytes", null).use { it.moveToNext() }
                }
                if (cacheSizeKb != 0) {
                    db.rawQuery("PRAGMA cache_size = $cacheSizeKb", null).use { it.moveToNext() }
                }
                db.rawQuery("PRAGMA temp_store = MEMORY", null).use { it.moveToNext() }
            } catch (_: Throwable) {
                // Ignore unsupported PRAGMAs on older/custom SQLite builds.
            }
            return AndroidSqliteConnection(db)
        }
    }
}

/**
 * `assets/` に同梱した SQLite DB（生ファイルまたは `.gz` 圧縮）をアプリ専用領域
 * （`context.getDatabasePath(...)`）へアトミック展開するインストーラ。
 *
 * - `<name>.sha256.txt` が存在する場合はハッシュ比較により初回および更新時のみ展開する。
 * - 展開は `.tmp` 経由のリネームで行うため、途中終了しても壊れた DB を残さない。
 * - 必ず `Dispatchers.IO` 等のバックグラウンドスレッドから呼び出すこと。
 */
object ImeAssetInstaller {
    private const val COPY_BUF_SIZE = 64 * 1024

    fun ensureDatabaseInstalled(
        context: Context,
        dbFileName: String,
        assetName: String = "$dbFileName.gz",
        sha256AssetName: String? = "${dbFileName.removeSuffix(".db")}.sha256.txt",
        isGzipped: Boolean = assetName.endsWith(".gz"),
    ): File {
        val dbFile = context.getDatabasePath(dbFileName)
        val parentDir = dbFile.parentFile
            ?: throw IOException("Database parent directory is null: $dbFile")
        if (!parentDir.exists() && !parentDir.mkdirs()) {
            throw IOException("Failed to create database directory: $parentDir")
        }

        val hashFile = File(parentDir, "$dbFileName.sha256")
        val expectedHash = sha256AssetName?.let { readOptionalAssetText(context, it) }
        val installedHash = if (hashFile.isFile) hashFile.readText().trim() else ""

        if (dbFile.isFile && dbFile.length() > 0L) {
            if (expectedHash == null || installedHash == expectedHash) {
                return dbFile
            }
        }

        val tmpFile = File(parentDir, "$dbFileName.tmp")
        if (tmpFile.exists()) tmpFile.delete()

        try {
            val input = openAssetStream(context, assetName, isGzipped)
            input.use { src ->
                BufferedOutputStream(FileOutputStream(tmpFile), COPY_BUF_SIZE).use { dst ->
                    val buf = ByteArray(COPY_BUF_SIZE)
                    while (true) {
                        val n = src.read(buf)
                        if (n <= 0) break
                        dst.write(buf, 0, n)
                    }
                    dst.flush()
                }
            }

            if (dbFile.exists() && !dbFile.delete()) {
                throw IOException("Failed to remove old DB file: $dbFile")
            }
            if (!tmpFile.renameTo(dbFile)) {
                throw IOException("Failed to rename $tmpFile to $dbFile")
            }
            if (expectedHash != null) {
                hashFile.writeText("$expectedHash\n")
            }
            return dbFile
        } catch (t: Throwable) {
            tmpFile.delete()
            throw t
        }
    }

    private fun openAssetStream(
        context: Context,
        assetName: String,
        isGzipped: Boolean,
    ): InputStream {
        if (!isGzipped) {
            return context.assets.open(assetName)
        }
        return try {
            GZIPInputStream(context.assets.open(assetName), COPY_BUF_SIZE)
        } catch (e: FileNotFoundException) {
            // AAPT2 automatically decompresses `.gz` assets and strips the `.gz` suffix when packaging APKs.
            if (assetName.endsWith(".gz")) {
                context.assets.open(assetName.removeSuffix(".gz"))
            } else {
                throw e
            }
        }
    }

    private fun readOptionalAssetText(context: Context, assetName: String): String? = try {
        context.assets.open(assetName).bufferedReader().use { it.readText().trim() }
    } catch (_: IOException) {
        null
    }
}

/**
 * Android アプリ向け 3 段階変換エンジン（Stage 1 `KanaSegmenter` ＋ Stage 2 `span_dict.db` ＋ Stage 3 `reranker_dict.db`）
 * のワンストップファサード。
 *
 * 呼び出し例（`Dispatchers.IO` 上）:
 * ```kotlin
 * val ime = AndroidSpanExpandIme.openFromAssets(context)
 * val results = ime.convert("くるまをみる", textBeforeCursor = "あたらしい")
 * val top = results.firstOrNull()?.topConversion()
 * ```
 */
class AndroidSpanExpandIme private constructor(
    val segmenter: KanaSegmenter,
    val engine: SpanExpandEngine,
) : Closeable {

    private val activeRequestId = AtomicLong(0L)

    /**
     * 現在進行中の変換探索をキャンセルする（連続キー入力や入力クリア時に呼び出す）。
     */
    fun cancelPending() {
        activeRequestId.incrementAndGet()
    }

    fun convert(
        hiraganaInput: String,
        textBeforeCursor: String = "",
        nBest: Int = 10,
        maxContextTokens: Int = 16,
        isCancelled: () -> Boolean = { false },
    ): List<ConversionResult> {
        val reqId = activeRequestId.incrementAndGet()
        return engine.decodeWithTextBeforeCursor(
            segmenter = segmenter,
            input = hiraganaInput,
            nBest = nBest,
            textBeforeCursor = textBeforeCursor,
            maxContextTokens = maxContextTokens,
            isCancelled = { activeRequestId.get() != reqId || isCancelled() },
        )
    }

    override fun close() {
        engine.close()
    }

    companion object {
        const val DEFAULT_BSEG_ASSET = "kana_seg_v3_conv1d.bin"
        const val DEFAULT_SPAN_DB_NAME = "span_dict.db"
        const val DEFAULT_RERANKER_DB_NAME = "reranker_dict.db"

        fun openFromAssets(
            context: Context,
            bsegAssetName: String = DEFAULT_BSEG_ASSET,
            spanDbName: String = DEFAULT_SPAN_DB_NAME,
            spanDbAssetName: String = "$spanDbName.gz",
            rerankerDbName: String? = DEFAULT_RERANKER_DB_NAME,
            rerankerDbAssetName: String? = rerankerDbName?.let { "$it.gz" },
            engineConfig: EngineConfig = EngineConfig(),
            styleRules: DecoderStyleRules = DecoderStyleRules(),
            roleWeight: Double = 200.0,
        ): AndroidSpanExpandIme {
            val segmenter = context.assets.open(bsegAssetName).use { KanaSegmenter.load(it) }
            val spanFile = ImeAssetInstaller.ensureDatabaseInstalled(
                context = context,
                dbFileName = spanDbName,
                assetName = spanDbAssetName,
            )
            val spanConn = AndroidSqliteConnection.openReadOnly(spanFile)
            val engine = try {
                SpanExpandEngine.open(spanConn, styleRules).apply {
                    this.roleWeight = roleWeight
                }
            } catch (t: Throwable) {
                spanConn.close()
                throw t
            }

            if (rerankerDbName != null && rerankerDbAssetName != null) {
                val rerankFile = ImeAssetInstaller.ensureDatabaseInstalled(
                    context = context,
                    dbFileName = rerankerDbName,
                    assetName = rerankerDbAssetName,
                )
                val rerankConn = AndroidSqliteConnection.openReadOnly(rerankFile)
                try {
                    val reranker = PpmiReranker.open(rerankConn, engineConfig, styleRules)
                    engine.attachPpmiReranker(reranker)
                } catch (t: Throwable) {
                    rerankConn.close()
                    engine.close()
                    throw t
                }
            }

            return AndroidSpanExpandIme(segmenter, engine)
        }
    }
}
