package ime.engine

import java.io.Closeable

/**
 * Platform-neutral read-only SQLite cursor abstraction so the core IME engine remains
 * 100% Pure Kotlin without direct `android.database.sqlite.*` or JDBC dependencies.
 */
interface SqliteCursor : Closeable {
    fun moveToNext(): Boolean
    fun getString(columnIndex: Int): String
    fun getLong(columnIndex: Int): Long
    fun getDouble(columnIndex: Int): Double
    fun getInt(columnIndex: Int): Int = getLong(columnIndex).toInt()
}

/**
 * Reusable single-row `Long` prepared query (avoids per-call SQL parsing and Cursor/CursorWindow
 * allocation on Android via `SQLiteStatement.simpleQueryForLong()`).
 *
 * Returns `null` when no row matches.
 */
interface SqliteLongQuery : Closeable {
    fun queryForStringArg(arg1: String): Long?
    fun queryForTwoLongArgs(arg1: Long, arg2: Long): Long?
}

/**
 * Platform-neutral read-only SQLite connection abstraction.
 *
 * - On Android: wrap `android.database.sqlite.SQLiteDatabase` via `AndroidSqliteConnection`.
 * - On JVM tests: wrap `java.sql.Connection` (e.g. `sqlite-jdbc`).
 */
interface SqliteConnection : Closeable {
    fun rawQuery(sql: String, selectionArgs: Array<String>? = null): SqliteCursor

    /**
     * Compiles a reusable single-value `Long` query.
     * Default implementation falls back to [rawQuery].
     */
    fun prepareLongQuery(sql: String): SqliteLongQuery = object : SqliteLongQuery {
        override fun queryForStringArg(arg1: String): Long? {
            rawQuery(sql, arrayOf(arg1)).use { c ->
                return if (c.moveToNext()) c.getLong(0) else null
            }
        }

        override fun queryForTwoLongArgs(arg1: Long, arg2: Long): Long? {
            rawQuery(sql, arrayOf(arg1.toString(), arg2.toString())).use { c ->
                return if (c.moveToNext()) c.getLong(0) else null
            }
        }

        override fun close() = Unit
    }
}
