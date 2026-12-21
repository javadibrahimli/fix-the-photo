package com.fixthephoto.mobile.data.local

import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Embedded
import androidx.room.Entity
import androidx.room.ForeignKey
import androidx.room.Index
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.Relation
import androidx.room.RoomDatabase
import androidx.room.Transaction
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import kotlinx.coroutines.flow.Flow

@Entity(tableName = "scans", indices = [Index("createdAt")])
internal data class ScanRow(
    @PrimaryKey val id: String,
    val createdAt: Long,
    val mode: String,
    val original: String,
    val color: String,
    val totalNanos: Long? = null,
)

@Entity(
    tableName = "steps",
    primaryKeys = ["scanId", "position"],
    foreignKeys = [ForeignKey(entity = ScanRow::class, parentColumns = ["id"], childColumns = ["scanId"], onDelete = ForeignKey.CASCADE)],
)
internal data class StepRow(
    val scanId: String,
    val position: Int,
    val stage: String,
    val decision: String,
    val before: String,
    val after: String,
    val metric: Double?,
    val evidence: String? = null,
    val corners: String? = null,
    val durationNanos: Long? = null,
)

@Entity(
    tableName = "messages",
    indices = [Index(value = ["scanId", "id"])],
    foreignKeys = [ForeignKey(entity = ScanRow::class, parentColumns = ["id"], childColumns = ["scanId"], onDelete = ForeignKey.CASCADE)],
)
internal data class MessageRow(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val scanId: String,
    val role: String,
    val text: String,
    val delivery: String,
    @ColumnInfo(defaultValue = "0") val comparisonId: Long = 0,
    @ColumnInfo(defaultValue = "'Processed'") val variant: String = "Processed",
    val model: String? = null,
    val endpoint: String? = null,
)

internal data class ScanDetails(
    @Embedded val scan: ScanRow,
    @Relation(parentColumn = "id", entityColumn = "scanId") val steps: List<StepRow>,
)

@Dao
internal interface ScanDao {
    @Query("SELECT * FROM scans ORDER BY createdAt DESC, id DESC")
    fun history(): Flow<List<ScanRow>>

    @Query("SELECT id FROM scans")
    suspend fun ids(): List<String>

    @Transaction
    @Query("SELECT * FROM scans WHERE id = :id")
    suspend fun scan(id: String): ScanDetails?

    @Insert suspend fun insertScan(scan: ScanRow)
    @Insert suspend fun insertSteps(steps: List<StepRow>)

    @Query("DELETE FROM scans WHERE id = :id")
    suspend fun deleteScan(id: String)

    @Query("SELECT * FROM messages WHERE scanId = :id ORDER BY id")
    fun messages(id: String): Flow<List<MessageRow>>

    @Query("SELECT * FROM messages WHERE scanId = :scanId AND id = :messageId")
    suspend fun message(scanId: String, messageId: Long): MessageRow?

    @Query("SELECT MIN(id) FROM messages WHERE scanId = :scanId AND role = 'User' AND id > :questionId")
    suspend fun nextQuestion(scanId: String, questionId: Long): Long?

    @Query("""
        DELETE FROM messages WHERE scanId = :scanId AND (
            (id = :questionId AND role = 'User') OR
            (role = 'Assistant' AND (comparisonId = :questionId OR
                (comparisonId = 0 AND id > :questionId AND (:nextId IS NULL OR id < :nextId))))
        )
    """)
    suspend fun deleteComparison(scanId: String, questionId: Long, nextId: Long?)

    @Insert suspend fun insertMessage(message: MessageRow): Long

    @Query("UPDATE messages SET text = :text, delivery = :delivery WHERE id = :id")
    suspend fun updateMessage(id: Long, text: String, delivery: String)

    @Query("UPDATE messages SET delivery = 'Interrupted' WHERE delivery = 'Pending' AND id IN (:ids)")
    suspend fun interruptReplies(ids: List<Long>)

    @Query("UPDATE messages SET delivery = 'Interrupted' WHERE delivery = 'Pending'")
    suspend fun interruptPending()
}

@Database(entities = [ScanRow::class, StepRow::class, MessageRow::class], version = 4, exportSchema = true)
internal abstract class ScanDatabase : RoomDatabase() {
    abstract fun dao(): ScanDao
}

internal val comparisonMigration = object : Migration(1, 2) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE steps ADD COLUMN evidence TEXT")
        db.execSQL("ALTER TABLE messages ADD COLUMN comparisonId INTEGER NOT NULL DEFAULT 0")
        db.execSQL("ALTER TABLE messages ADD COLUMN variant TEXT NOT NULL DEFAULT 'Processed'")
        db.execSQL("ALTER TABLE messages ADD COLUMN model TEXT")
        db.execSQL("ALTER TABLE messages ADD COLUMN endpoint TEXT")
    }
}

internal val cornersMigration = object : Migration(2, 3) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE steps ADD COLUMN corners TEXT")
    }
}


internal val timingMigration = object : Migration(3, 4) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE scans ADD COLUMN totalNanos INTEGER")
        db.execSQL("ALTER TABLE steps ADD COLUMN durationNanos INTEGER")
    }
}
