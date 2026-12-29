#include <sqlite3.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static sqlite3 *db;
static sqlite3_stmt *cursor;
static sqlite3_stmt *cache[16];
static unsigned next;
extern int32_t rmd_session(void);

static void check(int rc) {
    if (rc != SQLITE_OK) {
        fprintf(stderr, "sqlite: %s\n", sqlite3_errmsg(db));
        exit(2);
    }
}

uint64_t db_line(unsigned char *buf, size_t cap) {
    char *s = NULL;
    size_t alloc = 0;
    ssize_t n = getline(&s, &alloc, stdin);
    if (n < 0) { free(s); return 0; }
    while (n && (s[n-1] == '\n' || s[n-1] == '\r')) --n;
    if (!n || (size_t)n > cap) exit(2);
    memcpy(buf, s, n);
    free(s);
    return n;
}

void db_reply(const char *bytes, size_t n) {
    fwrite(bytes, 1, n, stdout);
    putchar('\n');
    fflush(stdout);
}

void db_tx(int32_t start) {
    if (!start && cursor) check(sqlite3_reset(cursor));
    check(sqlite3_exec(db, start ? "BEGIN" : "COMMIT", NULL, NULL, NULL));
}

void db_prepare(const char *sql, size_t n) {
    for (size_t i = 0; i < 16; ++i) {
        if (!cache[i]) continue;
        const char *old = sqlite3_sql(cache[i]);
        if (strlen(old) == n && !memcmp(old, sql, n)) {
            cursor = cache[i];
            check(sqlite3_reset(cursor));
            check(sqlite3_clear_bindings(cursor));
            return;
        }
    }
    check(sqlite3_prepare_v2(db, sql, (int)n, &cursor, NULL));
    check(sqlite3_finalize(cache[next]));
    cache[next] = cursor;
    next = (next + 1) % 16;
}

void db_bind(uint64_t slot, const char *s, size_t n) {
    check(sqlite3_bind_text(cursor, (int)slot, s ? s : "", (int)n, SQLITE_TRANSIENT));
}

int32_t db_next(void) {
    int rc = sqlite3_step(cursor);
    if (rc == SQLITE_DONE) return 0;
    if (rc != SQLITE_ROW) check(rc);
    return 1;
}

uint64_t db_text(int32_t col, unsigned char *out, size_t cap) {
    const unsigned char *s = sqlite3_column_text(cursor, col);
    size_t n = sqlite3_column_bytes(cursor, col);
    if (!s) exit(2);
    if (n > cap) exit(3);
    memcpy(out, s, n);
    return n;
}

int64_t db_int(int32_t col) { return sqlite3_column_int64(cursor, col); }
double db_real(int32_t col) { return sqlite3_column_double(cursor, col); }

int32_t db_blob(int32_t col, double *out, size_t n) {
    if (sqlite3_column_type(cursor, col) == SQLITE_NULL) return 0;
    if (sqlite3_column_type(cursor, col) != SQLITE_BLOB || (size_t)sqlite3_column_bytes(cursor, col) != n * 8) return -1;
    memcpy(out, sqlite3_column_blob(cursor, col), n * 8);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fputs("usage: rmd-search INDEX\n", stderr);
        return 2;
    }
    if (strcmp(argv[1], "--help") == 0) {
        puts("Usage: rmd-search INDEX | --backend\nRead one JSON query per line and write one JSON result per line.");
        return 0;
    }
    if (strcmp(argv[1], "--backend") == 0) {
        puts("blood");
        return 0;
    }
    check(sqlite3_open_v2(argv[1], &db, SQLITE_OPEN_READONLY, NULL));
    sqlite3_stmt *version;
    check(sqlite3_prepare_v2(db, "PRAGMA user_version", -1, &version, NULL));
    if (sqlite3_step(version) != SQLITE_ROW || sqlite3_column_int(version, 0) != 2) {
        fputs("expected an RMD version 2 index\n", stderr);
        return 2;
    }
    check(sqlite3_finalize(version));
    int32_t result = rmd_session();
    for (size_t i = 0; i < 16; ++i) check(sqlite3_finalize(cache[i]));
    check(sqlite3_close(db));
    if (result != 1) fputs("invalid or unsupported search request\n", stderr);
    return result == 1 ? 0 : 1;
}
