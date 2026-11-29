#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define MINIDB_MAGIC "MINIDB01"
#define MINIDB_VERSION 1u
#define MINIDB_HEADER_SIZE 4096ull
#define MINIDB_DEFAULT_BUCKETS 1048576ull
#define MINIDB_MAX_BUCKETS (1ull << 34)
#define MINIDB_REC_MAGIC 0x4d444252u /* RBDM */
#define MINIDB_APPEND_LOCK_OFFSET 0x3fffffffffffll
#define MINIDB_LOCK_BASE 0x400000000000ull

struct db_header {
    char magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t bucket_count;
    uint64_t bucket_offset;
    uint64_t data_offset;
    uint8_t pad[MINIDB_HEADER_SIZE - 8 - 4 - 4 - 8 - 8 - 8];
};

struct rec_header {
    uint32_t magic;
    uint32_t klen;
    uint32_t vlen;
    uint32_t reserved;
    uint64_t hash;
    uint64_t next;
};

static uint64_t fnv1a64(const unsigned char *p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h ? h : 1;
}

static int read_full(int fd, void *buf, size_t n, off_t off) {
    char *p = (char *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int write_full(int fd, const void *buf, size_t n, off_t off) {
    const char *p = (const char *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pwrite(fd, p + done, n - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int lock_region(int fd, short type, off_t start, off_t len) {
    struct flock fl;
    memset(&fl, 0, sizeof(fl));
    fl.l_type = type;
    fl.l_whence = SEEK_SET;
    fl.l_start = start;
    fl.l_len = len;
    while (fcntl(fd, F_SETLKW, &fl) < 0) {
        if (errno == EINTR) continue;
        return -1;
    }
    return 0;
}

static int unlock_region(int fd, off_t start, off_t len) {
    return lock_region(fd, F_UNLCK, start, len);
}

static void die_errno(const char *msg) {
    fprintf(stderr, "minidb: %s: %s\n", msg, strerror(errno));
    exit(1);
}

static void die_msg(const char *msg) {
    fprintf(stderr, "minidb: %s\n", msg);
    exit(1);
}

static int load_header(int fd, struct db_header *h) {
    if (read_full(fd, h, sizeof(*h), 0) < 0) return -1;
    if (memcmp(h->magic, MINIDB_MAGIC, 8) != 0) return -1;
    if (h->version != MINIDB_VERSION) return -1;
    if (h->bucket_count == 0 || h->bucket_count > MINIDB_MAX_BUCKETS) return -1;
    if (h->bucket_offset != MINIDB_HEADER_SIZE) return -1;
    if (h->data_offset != MINIDB_HEADER_SIZE + h->bucket_count * 8ull) return -1;
    return 0;
}

static off_t bucket_lock_offset(uint64_t bucket) {
    return (off_t)(MINIDB_LOCK_BASE + bucket);
}

static off_t bucket_pos(const struct db_header *h, uint64_t bucket) {
    return (off_t)(h->bucket_offset + bucket * 8ull);
}

static void usage(void) {
    fprintf(stderr,
        "usage:\n"
        "  minidb init DBFILE [BUCKETS]\n"
        "  minidb create DBFILE [BUCKETS]\n"
        "  minidb set DBFILE KEY VALUE\n"
        "  minidb get DBFILE KEY\n");
    exit(2);
}

static int cmd_init(const char *path, uint64_t buckets) {
    if (buckets == 0) buckets = MINIDB_DEFAULT_BUCKETS;
    if (buckets > MINIDB_MAX_BUCKETS) die_msg("bucket count is too large");

    int fd = open(path, O_RDWR | O_CREAT | O_EXCL, 0644);
    if (fd < 0) die_errno("open");

    if (lock_region(fd, F_WRLCK, 0, 1) < 0) die_errno("lock");

    struct db_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, MINIDB_MAGIC, 8);
    h.version = MINIDB_VERSION;
    h.bucket_count = buckets;
    h.bucket_offset = MINIDB_HEADER_SIZE;
    h.data_offset = MINIDB_HEADER_SIZE + buckets * 8ull;

    if (write_full(fd, &h, sizeof(h), 0) < 0) die_errno("write header");
    if (ftruncate(fd, (off_t)h.data_offset) < 0) die_errno("ftruncate");
    if (fdatasync(fd) < 0) die_errno("fdatasync");
    unlock_region(fd, 0, 1);
    close(fd);
    return 0;
}

static int cmd_set(const char *path, const char *key, const char *value) {
    size_t klen = strlen(key);
    size_t vlen = strlen(value);
    if (klen > UINT32_MAX || vlen > UINT32_MAX) die_msg("key or value is too large");

    int fd = open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) die_errno("open");

    struct db_header h;
    if (load_header(fd, &h) < 0) die_msg("invalid database file");

    uint64_t hash = fnv1a64((const unsigned char *)key, klen);
    uint64_t bucket = hash % h.bucket_count;
    off_t lockoff = bucket_lock_offset(bucket);
    if (lock_region(fd, F_WRLCK, lockoff, 1) < 0) die_errno("bucket lock");

    uint64_t old_head = 0;
    if (read_full(fd, &old_head, sizeof(old_head), bucket_pos(&h, bucket)) < 0) die_errno("read bucket");

    if (lock_region(fd, F_WRLCK, (off_t)MINIDB_APPEND_LOCK_OFFSET, 1) < 0) die_errno("append lock");

    off_t end = lseek(fd, 0, SEEK_END);
    if (end < 0) die_errno("lseek");
    if ((uint64_t)end < h.data_offset) die_msg("corrupt database size");

    struct rec_header rh;
    memset(&rh, 0, sizeof(rh));
    rh.magic = MINIDB_REC_MAGIC;
    rh.klen = (uint32_t)klen;
    rh.vlen = (uint32_t)vlen;
    rh.hash = hash;
    rh.next = old_head;

    if (write_full(fd, &rh, sizeof(rh), end) < 0) die_errno("write record header");
    if (write_full(fd, key, klen, end + (off_t)sizeof(rh)) < 0) die_errno("write key");
    if (write_full(fd, value, vlen, end + (off_t)sizeof(rh) + (off_t)klen) < 0) die_errno("write value");

    uint64_t new_head = (uint64_t)end;
    if (write_full(fd, &new_head, sizeof(new_head), bucket_pos(&h, bucket)) < 0) die_errno("write bucket");
    if (fdatasync(fd) < 0) die_errno("fdatasync");

    unlock_region(fd, (off_t)MINIDB_APPEND_LOCK_OFFSET, 1);
    unlock_region(fd, lockoff, 1);
    close(fd);
    return 0;
}

static int key_matches(int fd, const struct rec_header *rh, off_t pos, const char *key, size_t klen) {
    if (rh->klen != klen) return 0;
    char stackbuf[256];
    char *buf = stackbuf;
    if (klen > sizeof(stackbuf)) {
        buf = (char *)malloc(klen);
        if (!buf) die_msg("out of memory");
    }
    int ok = 0;
    if (read_full(fd, buf, klen, pos + (off_t)sizeof(*rh)) == 0 && memcmp(buf, key, klen) == 0) ok = 1;
    if (buf != stackbuf) free(buf);
    return ok;
}

static int cmd_get(const char *path, const char *key) {
    size_t klen = strlen(key);
    if (klen > UINT32_MAX) die_msg("key is too large");

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) die_errno("open");

    struct db_header h;
    if (load_header(fd, &h) < 0) die_msg("invalid database file");

    uint64_t hash = fnv1a64((const unsigned char *)key, klen);
    uint64_t bucket = hash % h.bucket_count;
    off_t lockoff = bucket_lock_offset(bucket);
    if (lock_region(fd, F_RDLCK, lockoff, 1) < 0) die_errno("bucket lock");

    uint64_t pos = 0;
    if (read_full(fd, &pos, sizeof(pos), bucket_pos(&h, bucket)) < 0) die_errno("read bucket");

    struct stat st;
    if (fstat(fd, &st) < 0) die_errno("fstat");
    uint64_t fsize = (uint64_t)st.st_size;

    while (pos != 0) {
        if (pos < h.data_offset || pos + sizeof(struct rec_header) > fsize) die_msg("corrupt record pointer");
        struct rec_header rh;
        if (read_full(fd, &rh, sizeof(rh), (off_t)pos) < 0) die_errno("read record");
        if (rh.magic != MINIDB_REC_MAGIC) die_msg("corrupt record magic");
        uint64_t end = pos + sizeof(rh) + (uint64_t)rh.klen + (uint64_t)rh.vlen;
        if (end > fsize) die_msg("truncated record");
        if (rh.hash == hash && key_matches(fd, &rh, (off_t)pos, key, klen)) {
            char *val = (char *)malloc((size_t)rh.vlen);
            if (rh.vlen && !val) die_msg("out of memory");
            if (read_full(fd, val, rh.vlen, (off_t)pos + (off_t)sizeof(rh) + (off_t)rh.klen) < 0) die_errno("read value");
            if (rh.vlen && fwrite(val, 1, rh.vlen, stdout) != rh.vlen) die_errno("write stdout");
            fputc('\n', stdout);
            free(val);
            unlock_region(fd, lockoff, 1);
            close(fd);
            return 0;
        }
        pos = rh.next;
    }

    unlock_region(fd, lockoff, 1);
    close(fd);
    return 3;
}

int main(int argc, char **argv) {
    if (argc < 3) usage();
    const char *cmd = argv[1];
    if (strcmp(cmd, "init") == 0 || strcmp(cmd, "create") == 0) {
        if (argc != 3 && argc != 4) usage();
        uint64_t buckets = MINIDB_DEFAULT_BUCKETS;
        if (argc == 4) {
            char *endp = NULL;
            errno = 0;
            buckets = strtoull(argv[3], &endp, 10);
            if (errno || !endp || *endp) die_msg("invalid bucket count");
        }
        return cmd_init(argv[2], buckets);
    }
    if (strcmp(cmd, "set") == 0) {
        if (argc != 5) usage();
        return cmd_set(argv[2], argv[3], argv[4]);
    }
    if (strcmp(cmd, "get") == 0) {
        if (argc != 4) usage();
        return cmd_get(argv[2], argv[3]);
    }
    usage();
    return 2;
}
