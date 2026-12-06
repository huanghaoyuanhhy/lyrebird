package store

import (
	"strings"
	"testing"

	"github.com/milvus-io/milvus/client/v3/column"
	"github.com/milvus-io/milvus/client/v3/entity"
	"github.com/milvus-io/milvus/client/v3/milvusclient"

	"github.com/huanghaoyuanhhy/lyrebird/internal/translate"
)

func fixtureFields() []*entity.Field {
	return []*entity.Field{
		entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true),
		entity.NewField().WithName("name").WithDataType(entity.FieldTypeVarChar).WithMaxLength(64),
		entity.NewField().WithName("price").WithDataType(entity.FieldTypeDouble),
		entity.NewField().WithName("meta").WithDataType(entity.FieldTypeJSON),
	}
}

func TestBuildProjection(t *testing.T) {
	fields := fixtureFields()

	t.Run("default fetches and returns every field", func(t *testing.T) {
		p, err := buildProjection(fields, nil, translate.SourceFilter{FetchSource: true})
		if err != nil {
			t.Fatal(err)
		}
		want := []string{"id", "name", "price", "meta"}
		if got := strings.Join(p.fetch, ","); got != strings.Join(want, ",") {
			t.Errorf("fetch = %v, want %v", p.fetch, want)
		}
		if got := strings.Join(p.source, ","); got != strings.Join(want, ",") {
			t.Errorf("source = %v, want %v", p.source, want)
		}
	})

	t.Run("_source false fetches only the primary key", func(t *testing.T) {
		p, err := buildProjection(fields, nil, translate.SourceFilter{FetchSource: false})
		if err != nil {
			t.Fatal(err)
		}
		if len(p.source) != 0 {
			t.Errorf("source = %v, want none", p.source)
		}
		if len(p.fetch) != 1 || p.fetch[0] != "id" {
			t.Errorf("fetch = %v, want [id]", p.fetch)
		}
	})

	t.Run("includes match exact names and drop unknowns", func(t *testing.T) {
		src := translate.SourceFilter{FetchSource: true, Includes: []string{"price", "nope"}}
		p, err := buildProjection(fields, nil, src)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(p.source, ","); got != "price" {
			t.Errorf("source = %v, want [price]", p.source)
		}
		// unknown includes vanish, but the primary key still comes back for _id
		if got := strings.Join(p.fetch, ","); got != "price,id" {
			t.Errorf("fetch = %v, want [price id]", p.fetch)
		}
	})

	t.Run("prefix includes expand against the schema", func(t *testing.T) {
		src := translate.SourceFilter{FetchSource: true, Includes: []string{"p.*"}}
		p, err := buildProjection(fields, nil, src)
		if err != nil {
			t.Fatal(err)
		}
		if len(p.source) != 0 {
			t.Errorf("source = %v, want none (nothing matches p.*)", p.source)
		}
	})

	t.Run("excludes remove exact and prefix matches", func(t *testing.T) {
		src := translate.SourceFilter{FetchSource: true, Excludes: []string{"meta", "price"}}
		p, err := buildProjection(fields, nil, src)
		if err != nil {
			t.Fatal(err)
		}
		if got := strings.Join(p.source, ","); got != "id,name" {
			t.Errorf("source = %v, want [id name]", p.source)
		}
	})

	t.Run("function outputs never join the default projection", func(t *testing.T) {
		fields := append(fixtureFields(),
			entity.NewField().WithName("sparse").WithDataType(entity.FieldTypeSparseVector))
		p, err := buildProjection(fields, []string{"sparse"}, translate.SourceFilter{FetchSource: true})
		if err != nil {
			t.Fatal(err)
		}
		for _, name := range p.fetch {
			if name == "sparse" {
				t.Errorf("function output %q leaked into fetch: %v", name, p.fetch)
			}
		}
		if len(p.source) != len(p.fetch) {
			t.Errorf("source %v and fetch %v should agree here", p.source, p.fetch)
		}
	})
}

func TestBuildOrderBy(t *testing.T) {
	fields := fixtureFields()

	t.Run("empty sort yields nil specs", func(t *testing.T) {
		got, err := buildOrderBy(fields, nil)
		if err != nil {
			t.Fatal(err)
		}
		if got != nil {
			t.Errorf("specs = %v, want nil", got)
		}
	})

	t.Run("renders direction and optional null ordering", func(t *testing.T) {
		got, err := buildOrderBy(fields, []translate.SortClause{
			{Field: "price", Desc: true},
			{Field: "name"},
			{Field: "id", Desc: true, Nulls: translate.NullsLast},
			{Field: "price", Nulls: translate.NullsFirst},
		})
		if err != nil {
			t.Fatal(err)
		}
		want := "price:desc,name:asc,id:desc:nulls_last,price:asc:nulls_first"
		if strings.Join(got, ",") != want {
			t.Errorf("specs = %v, want %s", got, want)
		}
	})

	t.Run("rejects non-scalar, unknown, and injected field names", func(t *testing.T) {
		for _, field := range []string{"meta", "ghost", "price:desc,id"} {
			if _, err := buildOrderBy(fields, []translate.SortClause{{Field: field}}); err == nil {
				t.Errorf("expected error sorting on %q", field)
			}
		}
	})
}

func TestBuildQueryOption(t *testing.T) {
	queryParam := func(t *testing.T, opt milvusclient.QueryOption, key string) (string, bool) {
		t.Helper()
		req, err := opt.Request()
		if err != nil {
			t.Fatalf("Request(): %v", err)
		}
		for _, kv := range req.GetQueryParams() {
			if kv.GetKey() == key {
				return kv.GetValue(), true
			}
		}
		return "", false
	}

	t.Run("with sort pushes order_by_fields with offset and limit", func(t *testing.T) {
		opt := buildQueryOption("items", "price > 10", []string{"name", "id"}, []string{"price:desc:nulls_last", "name:asc"}, 5, 10)
		req, err := opt.Request()
		if err != nil {
			t.Fatalf("Request(): %v", err)
		}
		if got, ok := queryParam(t, opt, "order_by_fields"); !ok || got != "price:desc:nulls_last,name:asc" {
			t.Errorf("order_by_fields = %q (present=%v), want price:desc:nulls_last,name:asc", got, ok)
		}
		if got, _ := queryParam(t, opt, "offset"); got != "5" {
			t.Errorf("offset = %q, want 5", got)
		}
		if got, _ := queryParam(t, opt, "limit"); got != "10" {
			t.Errorf("limit = %q, want 10", got)
		}
		if got := strings.Join(req.GetOutputFields(), ","); got != "name,id" {
			t.Errorf("output_fields = %q, want name,id (sort field need not be fetched)", got)
		}
	})

	t.Run("without sort omits order_by_fields", func(t *testing.T) {
		opt := buildQueryOption("items", "", []string{"id"}, nil, 0, 10)
		if got, ok := queryParam(t, opt, "order_by_fields"); ok {
			t.Errorf("unexpected order_by_fields = %q", got)
		}
	})
}

func TestTranslateFieldType(t *testing.T) {
	cases := []struct {
		field *entity.Field
		want  translate.FieldType
	}{
		{entity.NewField().WithName("k").WithDataType(entity.FieldTypeVarChar), translate.TypeKeyword},
		{entity.NewField().WithName("t").WithDataType(entity.FieldTypeVarChar).WithTypeParams("enable_analyzer", "true"), translate.TypeText},
		{entity.NewField().WithName("n").WithDataType(entity.FieldTypeInt64), translate.TypeNumber},
		{entity.NewField().WithName("f").WithDataType(entity.FieldTypeFloat), translate.TypeNumber},
		{entity.NewField().WithName("b").WithDataType(entity.FieldTypeBool), translate.TypeBool},
		{entity.NewField().WithName("j").WithDataType(entity.FieldTypeJSON), translate.TypeUnknown},
		{entity.NewField().WithName("v").WithDataType(entity.FieldTypeFloatVector).WithDim(4), translate.TypeVector},
		// only fp32 maps to TypeVector: SearchSpec.Vector is []float32, so
		// the other vector families must fail at translation time, not
		// mismatch server-side
		{entity.NewField().WithName("v16").WithDataType(entity.FieldTypeFloat16Vector).WithDim(4), translate.TypeUnknown},
		{entity.NewField().WithName("bv16").WithDataType(entity.FieldTypeBFloat16Vector).WithDim(4), translate.TypeUnknown},
		{entity.NewField().WithName("bv").WithDataType(entity.FieldTypeBinaryVector).WithDim(8), translate.TypeUnknown},
		{entity.NewField().WithName("sv").WithDataType(entity.FieldTypeSparseVector), translate.TypeUnknown},
	}
	for _, tc := range cases {
		if got := translateFieldType(tc.field); got != tc.want {
			t.Errorf("translateFieldType(%s) = %s, want %s", tc.field.Name, got, tc.want)
		}
	}
}

func TestHitID(t *testing.T) {
	pk := entity.NewField().WithName("id").WithDataType(entity.FieldTypeInt64).WithIsPrimaryKey(true)
	if id, err := hitID(row{"id": int64(42)}, pk); err != nil || id != "42" {
		t.Errorf("int64 pk id = %q, err %v", id, err)
	}

	strPk := entity.NewField().WithName("sku").WithDataType(entity.FieldTypeVarChar).WithIsPrimaryKey(true)
	if id, err := hitID(row{"sku": "a-1"}, strPk); err != nil || id != "a-1" {
		t.Errorf("varchar pk id = %q, err %v", id, err)
	}

	if _, err := hitID(row{}, pk); err == nil {
		t.Error("missing pk should error")
	}
}

func TestRowsOf(t *testing.T) {
	rs := milvusclient.ResultSet{
		ResultCount: 2,
		Fields: milvusclient.DataSet{
			column.NewColumnInt64("id", []int64{1, 2}),
			column.NewColumnVarChar("name", []string{"a", "b"}),
		},
	}
	rows := rowsOf(rs, []string{"id", "name"})
	if len(rows) != 2 {
		t.Fatalf("rows = %d, want 2", len(rows))
	}
	if rows[1]["name"] != "b" || rows[1]["id"] != int64(2) {
		t.Errorf("row 1 = %v", rows[1])
	}
	if rowsOf(milvusclient.ResultSet{}, []string{"id"}) != nil {
		t.Error("empty result set should yield no rows")
	}
}

func TestRowsOfNullableColumn(t *testing.T) {
	// compact encoding: values hold only the non-null entries, validData is
	// full-length and marks the nulls
	col, err := column.NewNullableColumnVarChar("note",
		[]string{"alpha note", "charlie note"}, []bool{true, false, true, false})
	if err != nil {
		t.Fatal(err)
	}
	rs := milvusclient.ResultSet{
		ResultCount: 4,
		Fields:      milvusclient.DataSet{column.NewColumnInt64("id", []int64{1, 2, 3, 4}), col},
	}
	rows := rowsOf(rs, []string{"id", "note"})
	if rows[0]["note"] != "alpha note" || rows[2]["note"] != "charlie note" {
		t.Errorf("valid cells wrong: %v", rows)
	}
	if rows[1]["note"] != nil || rows[3]["note"] != nil {
		t.Errorf("null cells should read as nil, got %v", rows)
	}
}
