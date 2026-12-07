module tb_my_ce;
  timeunit 1ns;
  timeprecision 1ps;

  import fpnew_pkg::*;

  // signal declaration
  logic        clk, rst_n;
  logic [15:0] x, w, y, z;
  logic [2:0] fma_boxed;
  logic [1:0] noncomp_boxed;

  fpnew_pkg::roundmode_e stage1;
  fpnew_pkg::roundmode_e stage2;

  fpnew_pkg::operation_e op1;
  fpnew_pkg::operation_e op2;
  logic op_mod;

  //tag and auxiliary signals
  logic tag;
  logic aux;

  //handshake and control
  logic in_valid, in_ready;
  logic out_valid, out_ready;
  logic reg_enable, flush;

  //Additional output signals
  fpnew_pkg::status_t status; //fpnew_pkg can be remove as alreadt import fpnew package
  logic extension_bit;
  fpnew_pkg::classmask_e class_mask;
  logic is_class;
  logic tag_out, aux_out;
  logic busy;

  // Module-scope variable used by force
  logic [2:0][15:0] forced_operands;

  int total_faults = 0;
  int changed_count = 0;
  int status_only_changed = 0;
  int unchanged_count = 0;
  int golden_mismatch = 0;   // baseline runs that disagree with the Python golden z

  // CSV output file descriptor
  int csv_fd;
  string samples_file = "samples.txt";
  string csv_file     = "fi_results.csv";
  int    max_samples  = 0;
  bit    verbose      = 1'b0;

  // clock
  initial clk = 1'b0;
  always #5ns clk = ~clk;

  // dut
    redmule_ce #(
    .FpFormat    ( fpnew_pkg::FP16       ),
    .NumPipeRegs ( 3                     ),
    .PipeConfig  ( fpnew_pkg::DISTRIBUTED),
    .Stallable   ( 1'b1                  )
) u_ce (//ce instantiation
    .clk_i              ( clk           ),
    .rst_ni             ( rst_n         ),

    .x_input_i          ( x             ),
    .w_input_i          ( w             ),
    .y_bias_i           ( y             ),

    .fma_is_boxed_i     ( fma_boxed     ),
    .noncomp_is_boxed_i ( noncomp_boxed ),

    .stage1_rnd_i       ( stage1        ),
    .stage2_rnd_i       ( stage2        ),

    .op1_i              ( op1           ),
    .op2_i              ( op2           ),
    .op_mod_i           ( op_mod        ),

    .tag_i              ( tag           ),
    .aux_i              ( aux           ),

    .in_valid_i         ( in_valid      ),
    .in_ready_o         ( in_ready      ),

    .reg_enable_i       ( reg_enable    ),
    .flush_i            ( flush         ),

    .z_output_o         ( z             ),
    .status_o           ( status        ),
    .extension_bit_o    ( extension_bit ),
    .class_mask_o       ( class_mask    ),
    .is_class_o         ( is_class      ),
    .tag_o              ( tag_out       ),
    .aux_o              ( aux_out       ),

    .out_valid_o        ( out_valid     ),
    .out_ready_i        ( out_ready     ),
    .busy_o             ( busy          )
);


// Helper functions
  function automatic string operand_name(input int idx);
    case (idx)
      0: return "x";
      1: return "w";
      2: return "y";
      default: return "UNKNOWN";
    endcase
  endfunction

  function automatic string field_name(input int bit_idx);
    if (bit_idx == 15)
      return "SIGN";
    else if (bit_idx >= 10)// bigger than 10
      return "EXPONENT";
    else
      return "FRACTION";
  endfunction

// ==================
// A. Fault Injection
// ==================
task automatic run_transaction(
    input logic [15:0] x_value,
    input logic [15:0] w_value,
    input logic [15:0] y_value,
    input int operand_idx,
    input int bit_idx,
    output logic [15:0] observed_z,
    output fpnew_pkg::status_t observed_status);

    bit received;
    logic [2:0][15:0] original_operands;
    received = 1'b0;
    observed_z = 'x;
    observed_status = 'x;

//1: prepare inputs
    @(negedge clk);
    x = x_value;
    w = w_value;
    y = y_value;
    in_valid = 1'b1;

//2. Wait for input handshake
    do begin
      @(posedge clk);
    end while (in_ready !== 1'b1);

//3. wait 1ps make sure DUT been updated
    #1ps;

//4. Check that the FMA input stage is valid
    if (u_ce.op1_fma_i.inp_pipe_valid_q[1] !== 1'b1) $fatal(1, "[FI] Input pipeline is not valid");//as inp_pipe_valid_q[0]    = in_valid_i;
    original_operands = u_ce.op1_fma_i.inp_pipe_operands_q[1];
    if (verbose) $display("[CAPTURE] operands=%h", original_operands);

//5. Check the operand mapping and captured values
    if (original_operands !== {y_value, w_value, x_value}) $fatal(1, "[FI] Unexpected input register contents: %h", original_operands);

//6. Inject one bit flip
    if (operand_idx >= 0) begin
      forced_operands = original_operands;
      forced_operands[operand_idx][bit_idx] = ~forced_operands[operand_idx][bit_idx];
      if (verbose) $display("[INJECT] op=%s bit=%0d old=%h new=%h", operand_name(operand_idx), bit_idx, original_operands[operand_idx], forced_operands[operand_idx]);
      force u_ce.op1_fma_i.inp_pipe_operands_q[1] = forced_operands;

//7. Verify that injection actually happened
      if (u_ce.op1_fma_i.inp_pipe_operands_q[1] !== forced_operands) $fatal(1, "[FI] Injection failed: operand=%0d bit=%0d",operand_idx, bit_idx);
    end

//8. stop new input transactions
    @(negedge clk);
    in_valid = 1'b0;
    @(posedge clk);
    #1ps;

//9. Make sure internal pipeline capture the affected computation
    if (u_ce.op1_fma_i.mid_pipe_valid_q[1] !== 1'b1) $fatal(1, "[FI] Internal pipeline not valid");
//10. Release bit flip
    if (operand_idx >= 0) begin release u_ce.op1_fma_i.inp_pipe_operands_q[1];
    end

//11. Poll the output until a valid result is available
    for (int cycle = 0; cycle < 30; cycle++) begin
      if (out_valid === 1'b1) begin
        observed_z = z; observed_status = status; received = 1'b1;
        break;
      end
      @(posedge clk);
      #1ps;
    end
    if (!received) $fatal(1, "[FI] Output timeout: operand=%0d bit=%0d", operand_idx, bit_idx);
  endtask


// ============================================================
// B. Run Fault-free and 48 Single-bit Fault Injections for one sample
// ============================================================
    task automatic run_sample(
    input int          sample_id,
    input logic [15:0] x_value,
    input logic [15:0] w_value,
    input logic [15:0] y_value,
    input logic [15:0] golden_z      // exact FP16 FMA computed by gemm_fi.py
);

    logic [15:0] reference_z;
    logic [15:0] fault_z;

    fpnew_pkg::status_t reference_status;
    fpnew_pkg::status_t fault_status;

    // 1. Check Fault-free baseline
    run_transaction(x_value, w_value, y_value, -1, 0, reference_z, reference_status);
    if (reference_z !== golden_z) begin
        golden_mismatch++;
        $error("[GOLDEN MISMATCH] sample=%0d x=%h w=%h y=%h rtl=%h golden=%h", sample_id, x_value, w_value, y_value, reference_z, golden_z);
    end

    // 2. Fault injection sweep
        for (int operand_idx = 0; operand_idx < 3; operand_idx++) begin
            for (int bit_idx = 0; bit_idx < 16; bit_idx++) begin
            run_transaction(x_value, w_value, y_value, operand_idx, bit_idx, fault_z, fault_status);
            total_faults++;

            record_fault_metrics(total_faults, sample_id, operand_name(operand_idx), bit_idx, x_value, w_value, y_value, reference_z, fault_z, reference_status, fault_status);
            if (fault_z !== reference_z) begin
                changed_count++;
            if (verbose) $display("[RESULT_CHANGED] sample=%0d op=%s bit=%0d field=%s golden=%h faulty=%h status=%b", sample_id, operand_name(operand_idx), bit_idx, field_name(bit_idx), reference_z, fault_z, fault_status);

            end else if (fault_status !== reference_status) begin
                status_only_changed++;
            if (verbose) $display("[STATUS_ONLY] sample=%0d op=%s bit=%0d field=%s z=%h status=%b", sample_id, operand_name(operand_idx), bit_idx, field_name(bit_idx), fault_z, fault_status);

            end else begin
                unchanged_count++;
            if (verbose) $display("[UNCHANGED] sample=%0d op=%s bit=%0d field=%s z=%h", sample_id, operand_name(operand_idx), bit_idx, field_name(bit_idx), fault_z);
            end
        end
    end
endtask

  // Classify FP16 output values
  function automatic string fp16_kind(input logic [15:0] h);
    if (h[14:10] == 5'h1F) // 5h1F=2b11111
      return (h[9:0] == 0) ? "INF" : "NAN";
    if (h[14:0] == 0)
      return "ZERO";
    if (h[14:10] == 0)
      return "SUBNORMAL";
    return "NORMAL";
  endfunction

  // ============================================================
  // C. Compute all metrics for one injection and append one CSV row
  // ============================================================
  task automatic record_fault_metrics(
    input int                 test_id,
    input int                 sample_id,
    input string              operand,
    input int                 bit_idx,
    input logic [15:0]        x_ref,
    input logic [15:0]        w_ref,
    input logic [15:0]        y_ref,
    input logic [15:0]        z_ref,
    input logic [15:0]        z_fault,
    input fpnew_pkg::status_t status_ref,
    input fpnew_pkg::status_t status_fault);
  
    fpnew_pkg::status_t status_xor;
    status_xor = status_ref ^ status_fault;

    $fdisplay(csv_fd, "%0d,%0d,%s,%0d,%04h,%04h,%04h,%04h,%04h,%02h,%02h,%02h,%0d,%0d,%0d,%0d,%0d,%s,%s",
      test_id, sample_id, operand, bit_idx, x_ref, w_ref, y_ref, z_ref, z_fault, status_ref, status_fault, status_xor, status_xor.NV, status_xor.DZ, status_xor.OF, status_xor.UF, status_xor.NX, fp16_kind(z_ref), fp16_kind(z_fault));
  endtask

  
  //a. CE Latency Monitor, Measure input handshake to output handshake's cycles
  longint unsigned cycle_count = 0;
  longint unsigned input_cycles[$];// queue
  longint unsigned start_cycle;
  longint unsigned latency_cycles;

  always @(posedge clk) begin
    if (!rst_n) begin
      cycle_count = 0;
      input_cycles.delete();
    end
    else begin
      cycle_count++;
    //1. Input handshake
      if (in_valid === 1'b1 && in_ready === 1'b1) begin
        input_cycles.push_back(cycle_count); //add extra after the queue
        $display("[LATENCY] Input accepted: cycle=%0d time=%0t", cycle_count, $time);
      end
    // 2. Output handshake
      if (out_valid === 1'b1 && out_ready === 1'b1) begin
        if (input_cycles.size() == 0) $fatal(1, "[LATENCY] Output without input");
        start_cycle = input_cycles.pop_front();
        latency_cycles = cycle_count - start_cycle;
        $display("[LATENCY] Input cycle=%0d, Output cycle=%0d, Latency=%0d", start_cycle, cycle_count, latency_cycles);
        $display("[LATENCY] Output accepted: cycle=%0d time=%0t", cycle_count, $time);
        $display("[LATENCY RESULT] %0d clock cycles", latency_cycles);
      end
    end
  end

//main experiment
initial begin
    int          samples_fd;
    int          n_read;
    int          sample_id;
    logic [15:0] sx, sw, sy, sz;
    // Run-time options
    void'($value$plusargs("SAMPLES=%s", samples_file));
    void'($value$plusargs("CSV=%s", csv_file));
    void'($value$plusargs("MAX_SAMPLES=%d", max_samples));
    verbose = $test$plusargs("VERBOSE");

    rst_n = 1'b0;
    // Input operands
    x = 16'h0000; 
    w = 16'h0000; 
    y = 16'h0000;

    //Mark all operands as valid NaN-boxed values
    fma_boxed = 3'b111;
    noncomp_boxed = 2'b11;

    //Set both operation stages to round-to-nearest-even (RNE)
    stage1 = fpnew_pkg::RNE;
    stage2 = fpnew_pkg::RNE;

    // Only perform signle bit fault injection into input pipline registers of Stage 1FMA unit
    op1 = fpnew_pkg::FMADD;
    op2 = fpnew_pkg::MINMAX;
    op_mod = 1'b0;

    // // Transaction metadata (unused in the current test)
    tag = 1'b0;
    aux = 1'b0;

    // Handshake
    in_valid = 1'b0;
    out_ready = 1'b1;

    // Control(fixed value at here)
    reg_enable = 1'b1;
    flush = 1'b0;

    // Single reset driver
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    // Open input samples and output CSV
    samples_fd = $fopen(samples_file, "r");
    if (samples_fd == 0) $fatal(1, "[SAMPLES] Cannot open %s", samples_file);
    csv_fd = $fopen(csv_file, "w");
    if (csv_fd == 0) $fatal(1, "[CSV] Cannot open %s", csv_file);

    // Write CSV header
    $fdisplay(csv_fd, "%s", {
        "test_id,sample_id,operand,bit_idx,",
        "x,w,y,z_ref,z_fault,",
        "status_ref,status_fault,status_xor,",
        "NV,DZ,OF,UF,NX,",
        "ref_kind,fault_kind"});
        $display("[FI] samples=%s csv=%s", samples_file, csv_file);
 
    // One line per sample: x w y z_golden (hex)
    sample_id = 0;
    while (max_samples == 0 || sample_id < max_samples) begin
        n_read = $fscanf(samples_fd, "%h %h %h %h\n", sx, sw, sy, sz);
        if (n_read != 4) break;            // end of file (or malformed line)
        run_sample(sample_id, sx, sw, sy, sz);
        sample_id++;
        if (sample_id % 1000 == 0) $display("[FI] %0d samples done (%0d injections)", sample_id, total_faults);
    end
    $fclose(samples_fd);
 
    if (sample_id == 0) $fatal(1, "[SAMPLES] No samples read from %s", samples_file);

    // Final summary
    $display("[FI] Samples                   : %0d", sample_id);
    $display("[FI] Total injections          : %0d", total_faults);
    $display("[FI] Changed outputs           : %0d", changed_count);
    $display("[FI] Status only changed       : %0d", status_only_changed);
    $display("[FI] No observable change      : %0d", unchanged_count);
    $display("[FI] Golden-model mismatches   : %0d", golden_mismatch);
    $display("==================================");

    // Check classification consistency
    if (changed_count + status_only_changed + unchanged_count != total_faults)
        $fatal(1, "[FI] Classification count mismatch");

    // Close CSV file
    $fclose(csv_fd);
    $display("[CSV] Results saved to %s", csv_file);
    if (golden_mismatch != 0) $fatal(1, "[FI] RTL disagrees with the golden model on %0d samples", golden_mismatch);
    #20ns;
    $finish;
  end


  // =====================================================
  // RTL PIPELINE OBSERVER
  // Read actual register values after each clock edge
  // =====================================================
  always @(posedge clk) begin
    #1ps;  // Wait for nonblocking register updates
    if (rst_n) begin

      // INPUT REGISTER
      if (u_ce.op1_fma_i.inp_pipe_valid_q[1] === 1'b1) begin
        $display("\n[INPUT REGISTER] time=%0t", $time);
        $display("x = %04h", u_ce.op1_fma_i.inp_pipe_operands_q[1][0]);
        $display("w = %04h", u_ce.op1_fma_i.inp_pipe_operands_q[1][1]);
        $display("y = %04h", u_ce.op1_fma_i.inp_pipe_operands_q[1][2]);
        $display("tag = %b", u_ce.op1_fma_i.inp_pipe_tag_q[1]);
      end

      // MIDDLE REGISTER

      // OUTPUT REGISTER

    end
  end

  // ==========================================
  // Global timeout
  // ==========================================
  initial begin
    #1s;
    $fatal(1, "[TB] GLOBAL TIMEOUT");
  end

endmodule